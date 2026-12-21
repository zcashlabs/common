//! Opaque bytes for requested Ironwood outputs and for actions added by the builder.
//! Payloads are public. Distinctive padding can reveal which outputs are payments.

use crate::bundle::opaque_payloads::{OpaquePayload, OpaquePayloadError, OpaquePayloadLen};
use alloc::{sync::Arc, vec::Vec};
use core::fmt;

type FillerGeneratorFn = dyn Fn(&mut dyn rand::Rng) -> OpaquePayload + Send + Sync;

/// A caller-supplied generator producing one opaque payload for each action
/// without a requested output.
///
/// Wrap a closure with [`FillerGenerator::new`] and pass it via
/// [`FillerPayload::Generator`]. For example, a hybrid ML-KEM-768 sender can
/// supply genuine throwaway ciphertexts (`KeyGen + Encaps`) for every padding,
/// dummy, or non-hybrid action.
#[derive(Clone)]
pub struct FillerGenerator(Arc<FillerGeneratorFn>);

impl FillerGenerator {
    /// Wraps `generator` so it can be passed as [`FillerPayload::Generator`].
    pub fn new<F>(generator: F) -> Self
    where
        F: Fn(&mut dyn rand::Rng) -> OpaquePayload + Send + Sync + 'static,
    {
        Self(Arc::new(generator))
    }

    /// Produces one filler payload using `rng`.
    pub fn generate(&self, rng: &mut dyn rand::Rng) -> OpaquePayload {
        (self.0)(rng)
    }
}

impl fmt::Debug for FillerGenerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FillerGenerator(..)")
    }
}

impl PartialEq for FillerGenerator {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for FillerGenerator {}

/// Caller-selected payloads for actions without a requested output.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FillerPayload {
    /// Reuse these bytes for every filler. Distinctive filler can reveal which
    /// outputs the caller requested.
    Fixed(OpaquePayload),
    /// Generate fresh random bytes for each Action without a requested output.
    Random,
    /// Invoke a caller-supplied generator for each Action without a requested output.
    ///
    /// Every generated payload must have the bundle's declared [`OpaquePayloadLen`];
    /// otherwise building returns [`crate::builder::BuildError::FillerPayloadLengthMismatch`].
    Generator(FillerGenerator),
}

/// Payloads for requested outputs in insertion order, followed by change outputs.
/// The caller chooses how to fill the remaining actions. Note encryption is unchanged.
#[derive(Clone, Debug)]
pub struct OutputPayloads {
    pub(super) payload_len: OpaquePayloadLen,
    pub(super) requested_outputs: Vec<OpaquePayload>,
    filler: FillerPayload,
}

impl OutputPayloads {
    /// Assigns `requested_outputs` to payments and then change in insertion order.
    /// Actions without a requested output use `filler`. All payloads are `payload_len` bytes long.
    ///
    /// Returns [`OpaquePayloadError::LengthMismatch`] for the first requested payload, or fixed
    /// filler, of another length. The number of payloads must match the number of requested outputs at build time.
    pub fn new(
        payload_len: OpaquePayloadLen,
        requested_outputs: Vec<OpaquePayload>,
        filler: FillerPayload,
    ) -> Result<Self, OpaquePayloadError> {
        let fixed_filler = match &filler {
            FillerPayload::Fixed(payload) => Some(payload),
            FillerPayload::Random | FillerPayload::Generator(_) => None,
        };
        if let Some(found) = requested_outputs
            .iter()
            .chain(fixed_filler)
            .map(OpaquePayload::payload_len)
            .find(|found| *found != payload_len)
        {
            return Err(OpaquePayloadError::LengthMismatch {
                expected: payload_len,
                found,
            });
        }
        Ok(Self {
            payload_len,
            requested_outputs,
            filler,
        })
    }

    #[cfg(feature = "prover")]
    pub(super) fn in_action_order(
        self,
        count: usize,
        metadata: &super::BundleMetadata,
        rng: &mut impl rand::Rng,
    ) -> Result<super::OpaquePayloads, OpaquePayloadError> {
        let mut entries = alloc::vec![None; count];
        for (index, payload) in self.requested_outputs.into_iter().enumerate() {
            entries[metadata.output_indices[index]] = Some(payload);
        }
        let entries = entries
            .into_iter()
            .map(|entry| match entry {
                Some(payload) => Ok(payload),
                None => match &self.filler {
                    FillerPayload::Fixed(payload) => Ok(payload.clone()),
                    FillerPayload::Random => {
                        let mut bytes = alloc::vec![0; self.payload_len.get()];
                        rng.fill_bytes(&mut bytes);
                        Ok(OpaquePayload::from_bytes(bytes).expect("the declared length is valid"))
                    }
                    FillerPayload::Generator(generator) => {
                        let generated = generator.generate(rng);
                        let found = generated.payload_len();
                        if found != self.payload_len {
                            return Err(OpaquePayloadError::LengthMismatch {
                                expected: self.payload_len,
                                found,
                            });
                        }
                        Ok(generated)
                    }
                },
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(super::OpaquePayloads::from_payloads(
            nonempty::NonEmpty::from_vec(entries).expect("a built bundle contains actions"),
        )
        .expect("requested and padding payloads have the declared length"))
    }
}

#[cfg(all(test, feature = "prover", feature = "test-dependencies"))]
mod tests {
    use super::{FillerGenerator, FillerPayload, OutputPayloads};
    use crate::{
        Address,
        builder::{BuildError, Builder, BundleType},
        bundle::{
            BundleVersion, Flags,
            opaque_payloads::{OpaquePayload, OpaquePayloadError, OpaquePayloadLen},
        },
        keys::{FullViewingKey, PreparedIncomingViewingKey, Scope, SpendingKey},
        note_encryption::IronwoodDomain,
        tree::Anchor,
        value::NoteValue,
    };
    use alloc::{vec, vec::Vec};
    use rand::{SeedableRng, rngs::StdRng};
    use zcash_note_encryption::try_note_decryption;
    const SPENT_VALUE: u64 = 10_000;
    const PAID_VALUE: u64 = 5_000;
    fn rng() -> StdRng {
        StdRng::from_seed([7; 32])
    }

    fn fvk(seed: u8) -> FullViewingKey {
        FullViewingKey::from(&SpendingKey::from_bytes([seed; 32]).unwrap())
    }

    fn ironwood_builder(flags: Flags, anchor: Anchor) -> Builder {
        Builder::new(
            BundleType::DEFAULT,
            BundleVersion::ironwood_v3(),
            flags,
            anchor,
        )
        .unwrap()
    }

    fn payload(byte: u8) -> OpaquePayload {
        OpaquePayload::from_bytes(vec![byte]).unwrap()
    }

    fn with_padding(requested_outputs: Vec<OpaquePayload>) -> OutputPayloads {
        OutputPayloads::new(
            OpaquePayloadLen::new(1).unwrap(),
            requested_outputs,
            FillerPayload::Fixed(payload(0)),
        )
        .unwrap()
    }

    /// With more spends than requested outputs, the requested outputs, change included,
    /// keep their numbers and every other Action receives filler.
    #[test]
    fn roles_with_more_spends_than_outputs_and_change() {
        let version = BundleVersion::ironwood_v3();
        let owner = fvk(1);
        let (_, notes, anchor) = crate::builder::testing::shared_anchor_notes(
            SpendingKey::from_bytes([1; 32]).unwrap(),
            &[NoteValue::from_raw(SPENT_VALUE); 3],
            version.note_version(),
            [9; 32],
        );
        let mut builder = ironwood_builder(version.default_flags(), anchor);
        for (note, path) in notes {
            builder.add_spend(owner.clone(), note, path).unwrap();
        }
        builder
            .add_output(
                None,
                fvk(2).address(
                    crate::keys::Diversifier::from_bytes(Default::default()),
                    Scope::External,
                ),
                NoteValue::from_raw(PAID_VALUE),
                [0; 512],
            )
            .unwrap();
        builder
            .add_change_output(
                owner.clone(),
                None,
                owner.address(
                    crate::keys::Diversifier::from_bytes(Default::default()),
                    Scope::Internal,
                ),
                NoteValue::from_raw(PAID_VALUE),
                [0; 512],
            )
            .unwrap();
        builder
            .enable_opaque_payloads(with_padding(vec![payload(1), payload(2)]))
            .unwrap();
        let (bundle, meta) = builder.build::<i64>(rng()).unwrap().unwrap();
        let entries = bundle.opaque_payloads().unwrap();
        let mut expected = [0u8; 3];
        expected[meta.output_action_index(0).unwrap()] = 1;
        expected[meta.output_action_index(1).unwrap()] = 2;
        assert_eq!(entries.payload_count(), 3);
        for (index, byte) in expected.iter().enumerate() {
            assert_eq!(entries.payload(index).unwrap(), &[*byte]);
        }
        assert_eq!(
            bundle.clone().with_opaque_payloads(entries.clone()).err(),
            Some(crate::bundle::BundleError::OpaquePayloadsAlreadySet)
        );
    }

    /// The output paired with a spend gets padding even when change is shuffled.
    #[test]
    fn roles_when_spends_and_outputs_are_paired() {
        let version = BundleVersion::ironwood_v3();
        let owner = fvk(1);
        let (_, notes, anchor) = crate::builder::testing::shared_anchor_notes(
            SpendingKey::from_bytes([1; 32]).unwrap(),
            &[NoteValue::from_raw(SPENT_VALUE)],
            version.note_version(),
            [9; 32],
        );
        let mut builder = ironwood_builder(Flags::CROSS_ADDRESS_DISABLED, anchor);
        for (note, path) in notes {
            builder.add_spend(owner.clone(), note, path).unwrap();
        }
        let change_address: Address = owner.address(
            crate::keys::Diversifier::from_bytes(Default::default()),
            Scope::Internal,
        );
        builder
            .add_change_output(
                owner.clone(),
                None,
                change_address,
                NoteValue::from_raw(PAID_VALUE),
                [0; 512],
            )
            .unwrap();
        builder
            .enable_opaque_payloads(with_padding(vec![payload(1)]))
            .unwrap();
        let (bundle, meta) = builder.build::<i64>(rng()).unwrap().unwrap();
        let entries = bundle.opaque_payloads().unwrap();
        let change = meta.output_action_index(0).unwrap();
        let paired = meta.spend_action_index(0).unwrap();
        assert_eq!(entries.payload(change).unwrap(), &[1]);
        assert_eq!(entries.payload(paired).unwrap(), &[0]);
        let internal = PreparedIncomingViewingKey::new(&owner.to_ivk(Scope::Internal));
        let action = &bundle.actions()[change];
        let (note, address, _) =
            try_note_decryption(&IronwoodDomain::for_action(action), &internal, action).unwrap();
        assert_eq!(address, change_address);
        assert_eq!(note.value(), NoteValue::from_raw(PAID_VALUE));
    }

    #[test]
    fn unused_payloads_are_rejected() {
        let mut builder = ironwood_builder(
            BundleVersion::ironwood_v3().default_flags(),
            Anchor::empty_tree(),
        );
        builder
            .enable_opaque_payloads(with_padding(vec![payload(1)]))
            .unwrap();
        assert!(matches!(
            builder.build::<i64>(rng()),
            Err(BuildError::PayloadCountMismatch {
                outputs: 0,
                payloads: 1
            })
        ));
    }

    #[test]
    fn fixed_entries_have_the_declared_length() {
        const LEN: usize = 24;
        const FILL: u8 = 0x5c;
        let len = OpaquePayloadLen::new(LEN).unwrap();
        let payload = |len| OpaquePayload::from_bytes(vec![FILL; len]).unwrap();
        let mismatch = Some(OpaquePayloadError::LengthMismatch {
            expected: len,
            found: OpaquePayloadLen::new(LEN + 1).unwrap(),
        });
        assert_eq!(
            OutputPayloads::new(
                len,
                vec![payload(LEN), payload(LEN + 1)],
                FillerPayload::Random
            )
            .err(),
            mismatch
        );
        assert_eq!(
            OutputPayloads::new(
                len,
                vec![payload(LEN)],
                FillerPayload::Fixed(payload(LEN + 1))
            )
            .err(),
            mismatch
        );

        let mut builder = ironwood_builder(
            BundleVersion::ironwood_v3().default_flags(),
            Anchor::empty_tree(),
        );
        builder
            .add_output(
                None,
                fvk(2).address(
                    crate::keys::Diversifier::from_bytes(Default::default()),
                    Scope::External,
                ),
                NoteValue::ZERO,
                [0; 512],
            )
            .unwrap();
        builder
            .enable_opaque_payloads(
                OutputPayloads::new(len, vec![payload(LEN)], FillerPayload::Random).unwrap(),
            )
            .unwrap();
        assert_eq!(builder.opaque_payload_len(), Some(len));
        let (bundle, meta) = builder.build::<i64>(rng()).unwrap().unwrap();
        let opaque_payloads = bundle.opaque_payloads().unwrap();
        assert_eq!(opaque_payloads.payload_len(), len);
        let paid = meta.output_action_index(0).unwrap();
        for (index, bytes) in opaque_payloads.payloads().enumerate() {
            if index == paid {
                assert_eq!(bytes, payload(LEN).as_bytes());
            } else {
                assert_ne!(bytes, payload(LEN).as_bytes(), "action {index}");
            }
        }
    }

    #[test]
    fn generator_filler_supplies_distinct_payloads_and_checks_length() {
        const LEN: usize = 32;
        let len = OpaquePayloadLen::new(LEN).unwrap();
        let paid_payload = OpaquePayload::from_bytes(vec![0xaa; LEN]).unwrap();

        let calls = alloc::sync::Arc::new(core::sync::atomic::AtomicU8::new(0));
        let calls_for_gen = alloc::sync::Arc::clone(&calls);
        let generator = FillerGenerator::new(move |rng| {
            let tag = calls_for_gen.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let mut bytes = vec![0u8; LEN];
            rng.fill_bytes(&mut bytes);
            bytes[0] = tag;
            OpaquePayload::from_bytes(bytes).unwrap()
        });

        let mut builder = ironwood_builder(
            BundleVersion::ironwood_v3().default_flags(),
            Anchor::empty_tree(),
        );
        builder
            .add_output(
                None,
                fvk(2).address(
                    crate::keys::Diversifier::from_bytes(Default::default()),
                    Scope::External,
                ),
                NoteValue::ZERO,
                [0; 512],
            )
            .unwrap();
        builder
            .enable_opaque_payloads(
                OutputPayloads::new(
                    len,
                    vec![paid_payload.clone()],
                    FillerPayload::Generator(generator.clone()),
                )
                .unwrap(),
            )
            .unwrap();
        let (bundle, meta) = builder.build::<i64>(rng()).unwrap().unwrap();
        let opaque_payloads = bundle.opaque_payloads().unwrap();
        let paid_idx = meta.output_action_index(0).unwrap();
        let mut seen_tags = Vec::new();
        for (index, bytes) in opaque_payloads.payloads().enumerate() {
            if index == paid_idx {
                assert_eq!(bytes, paid_payload.as_bytes());
            } else {
                seen_tags.push(bytes[0]);
            }
        }
        assert_eq!(seen_tags, vec![0]);
        assert_eq!(
            alloc::format!("{generator:?}"),
            "FillerGenerator(..)"
        );
        assert_eq!(generator, generator.clone());

        // Generator returning the wrong length is rejected at build time.
        let bad_gen = FillerGenerator::new(|_| OpaquePayload::from_bytes(vec![0; LEN - 1]).unwrap());
        let mut builder = ironwood_builder(
            BundleVersion::ironwood_v3().default_flags(),
            Anchor::empty_tree(),
        );
        builder
            .add_output(
                None,
                fvk(2).address(
                    crate::keys::Diversifier::from_bytes(Default::default()),
                    Scope::External,
                ),
                NoteValue::ZERO,
                [0; 512],
            )
            .unwrap();
        builder
            .enable_opaque_payloads(
                OutputPayloads::new(
                    len,
                    vec![paid_payload],
                    FillerPayload::Generator(bad_gen),
                )
                .unwrap(),
            )
            .unwrap();
        assert!(matches!(
            builder.build::<i64>(rng()),
            Err(BuildError::FillerPayloadLengthMismatch(
                OpaquePayloadError::LengthMismatch { .. }
            ))
        ));
    }
}
