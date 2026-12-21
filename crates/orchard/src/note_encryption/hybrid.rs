//! Hybrid note encryption for Ironwood bundles of the v7 opaque payload variant.
//!
//! Each hybrid output derives its note encryption key `K` and outgoing cipher key `ock'`
//! from the classical Pallas ECDH shared secret, a caller-supplied 32-byte
//! [`HybridContribution`] (for example, an ML-KEM-768 shared secret), the action's opaque
//! payload leaf hash (`ZTxIdIrnPaylLeaf`, computed by [`opaque_payload_leaf_hash`]), and
//! a domain-separation [`HybridContext`]:
//!
//! ```text
//! entry_hash   = BLAKE2b-256("ZTxIdIrnPaylLeaf", payload)
//! context_hash = BLAKE2b-256("ZcashIwDlvHybCtx", context)
//! K            = BLAKE2b-256("ZcashIwDlvHybKDF", native_key || epk || contribution || cmx || entry_hash || context_hash)
//! ock'         = BLAKE2b-256("ZcashIwDlvHybOck", ock || entry_hash || context_hash)
//! ```
//!
//! Only the `ZTxIdIrnPaylLeaf`-bound `ock'` derivation is defined here; there is no
//! `enc_tag`-bound variant. Senders who prune raw payload bytes while retaining the
//! 32-byte `ZTxIdIrnPaylLeaf` digest can still recover outputs via
//! [`try_hybrid_output_recovery_with_leaf_hash`].

#[allow(unused_imports)]
use crate::backend::prelude::*;
use alloc::vec::Vec;
use core::fmt;

use blake2b_simd::Params;
use chacha20::ChaCha20;
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, aead::AeadInOut};
use cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use subtle::ConstantTimeEq;
use zcash_note_encryption::{
    COMPACT_NOTE_SIZE, Domain, ENC_CIPHERTEXT_SIZE, EphemeralKeyBytes, NOTE_PLAINTEXT_SIZE,
    NotePlaintextBytes, OUT_CIPHERTEXT_SIZE, OUT_PLAINTEXT_SIZE, OutPlaintextBytes,
};
use zeroize::{Zeroize, ZeroizeOnDrop};

use super::{CompactAction, IronwoodDomain};
use crate::{
    Address, Note,
    action::Action,
    bundle::commitments::opaque_payload_leaf_hash,
    keys::{EphemeralSecretKey, OutgoingViewingKey, PreparedIncomingViewingKey, SharedSecret},
    note::ExtractedNoteCommitment,
    value::ValueCommitment,
};

/// The personalization of the hash of a [`HybridContext`].
const CONTEXT_HASH_PERSONALIZATION: &[u8; 16] = b"ZcashIwDlvHybCtx";
/// The personalization of the hybrid note key `K`.
const NOTE_KEY_PERSONALIZATION: &[u8; 16] = b"ZcashIwDlvHybKDF";
/// The personalization of the hybrid outgoing cipher key `ock'`.
const OCK_PERSONALIZATION: &[u8; 16] = b"ZcashIwDlvHybOck";
/// The size of each hash the derivation uses and makes.
const HASH_SIZE: usize = 32;
/// The size of a symmetric key: a note key, a native or hybrid outgoing cipher key.
const KEY_SIZE: usize = 32;
/// The size of the encoded transmission key that starts an outgoing plaintext.
const PK_D_SIZE: usize = OUT_PLAINTEXT_SIZE - KEY_SIZE;
/// The size of the authentication tag that ends each ciphertext.
const TAG_SIZE: usize = ENC_CIPHERTEXT_SIZE - NOTE_PLAINTEXT_SIZE;
/// The nonce of every note encryption: each key encrypts one plaintext.
const NONCE: [u8; 12] = [0; 12];
const _: () = assert!(OUT_CIPHERTEXT_SIZE - OUT_PLAINTEXT_SIZE == TAG_SIZE);

/// The size of a [`HybridContribution`].
pub const HYBRID_CONTRIBUTION_SIZE: usize = 32;

/// The longest [`HybridContext`], in bytes. A context is a short public label, such as
/// a protocol name and version, not a payload; the bound keeps it one.
pub const MAX_HYBRID_CONTEXT_LEN: usize = 255;

/// A delivery scheme's 32-byte secret, bound into an output's hybrid note key.
///
/// The recipient must learn it (typically by decapsulating the action's opaque payload)
/// to decrypt the note. Anyone who learns it and the recipient's incoming viewing key
/// can decrypt the note, so it must come from a secret only the sender and recipient
/// share. It is cleared from memory when dropped, and its bytes are never printed.
pub struct HybridContribution([u8; HYBRID_CONTRIBUTION_SIZE]);

impl HybridContribution {
    /// Wraps a scheme's secret.
    pub fn from_bytes(bytes: [u8; HYBRID_CONTRIBUTION_SIZE]) -> Self {
        Self(bytes)
    }
}

impl fmt::Debug for HybridContribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HybridContribution(..)")
    }
}

impl Drop for HybridContribution {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl ZeroizeOnDrop for HybridContribution {}

/// Public bytes a delivery scheme binds into an output's hybrid keys, such as the name
/// and version of the scheme, so that keys derived for one scheme never decrypt under
/// another. At most [`MAX_HYBRID_CONTEXT_LEN`] bytes long; it may be empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HybridContext(Vec<u8>);

impl HybridContext {
    /// Returns the context `bytes`, or an error if they are longer than
    /// [`MAX_HYBRID_CONTEXT_LEN`].
    pub fn new(bytes: Vec<u8>) -> Result<Self, HybridContextTooLong> {
        if bytes.len() > MAX_HYBRID_CONTEXT_LEN {
            return Err(HybridContextTooLong { len: bytes.len() });
        }
        Ok(Self(bytes))
    }

    /// Returns the context's bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// A [`HybridContext`] longer than [`MAX_HYBRID_CONTEXT_LEN`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridContextTooLong {
    /// The length of the refused context.
    pub len: usize,
}

impl fmt::Display for HybridContextTooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a hybrid context of {} bytes is longer than the {MAX_HYBRID_CONTEXT_LEN} allowed",
            self.len
        )
    }
}

impl core::error::Error for HybridContextTooLong {}

/// Which key derivation opened an action's ciphertext during single-ECDH scanning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecryptionKind {
    /// Opened with the hybrid note key `K` bound to the opaque payload and contribution.
    Hybrid,
    /// Opened with the classical native ECDH note key after hybrid decryption missed.
    EcdhOnly,
}

/// Per-output hybrid encryption parameters carried by the bundle builder.
#[cfg(feature = "prover")]
#[derive(Debug)]
pub(crate) struct HybridOutputEncryption {
    pub(crate) contribution: HybridContribution,
    pub(crate) context: HybridContext,
}

/// A 32-byte symmetric key, cleared from memory when dropped.
pub(crate) struct Key([u8; KEY_SIZE]);

impl Key {
    #[cfg(test)]
    pub(crate) fn as_bytes(&self) -> &[u8; KEY_SIZE] {
        &self.0
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl ZeroizeOnDrop for Key {}

/// The public inputs that bind both hybrid keys of an output to its opaque payload leaf
/// hash (`ZTxIdIrnPaylLeaf`) and scheme context.
pub(crate) struct Binding {
    entry_hash: [u8; HASH_SIZE],
    context_hash: [u8; HASH_SIZE],
}

impl Binding {
    pub(crate) fn new(payload: &[u8], context: &HybridContext) -> Self {
        let leaf_hash: [u8; HASH_SIZE] = opaque_payload_leaf_hash(payload)
            .as_bytes()
            .try_into()
            .expect("the leaf hash is 32 bytes");
        Self::from_leaf_hash(&leaf_hash, context)
    }

    pub(crate) fn from_leaf_hash(leaf_hash: &[u8; HASH_SIZE], context: &HybridContext) -> Self {
        Self {
            entry_hash: *leaf_hash,
            context_hash: hash(CONTEXT_HASH_PERSONALIZATION, &[context.as_bytes()]),
        }
    }
}

fn hash(personal: &[u8; 16], parts: &[&[u8]]) -> [u8; HASH_SIZE] {
    let mut state = Params::new()
        .hash_length(HASH_SIZE)
        .personal(personal)
        .to_state();
    for part in parts {
        state.update(part);
    }
    state
        .finalize()
        .as_bytes()
        .try_into()
        .expect("the hash length is 32 bytes")
}

/// `KDF(sharedSecret, epk)`, the native note key.
fn native_key(shared_secret: SharedSecret, ephemeral_key: &EphemeralKeyBytes) -> Key {
    Key(
        IronwoodDomain::kdf(shared_secret, ephemeral_key).as_bytes()[..KEY_SIZE]
            .try_into()
            .expect("the Orchard KDF output is at least 32 bytes"),
    )
}

/// The native note key of the output that published `ephemeral_key`, as the holder of
/// `ivk` derives it, or `None` if the ephemeral key does not parse.
pub(crate) fn recipient_native_key(
    ivk: &PreparedIncomingViewingKey,
    ephemeral_key: &EphemeralKeyBytes,
) -> Option<Key> {
    let epk = IronwoodDomain::prepare_epk(IronwoodDomain::epk(ephemeral_key)?);
    Some(native_key(
        IronwoodDomain::ka_agree_dec(ivk, &epk),
        ephemeral_key,
    ))
}

/// The native outgoing cipher key `ock` of an output, as the holder of `ovk` derives it.
pub(crate) fn native_ock(
    ovk: &OutgoingViewingKey,
    cv_net: &ValueCommitment,
    cmx: &ExtractedNoteCommitment,
    ephemeral_key: &EphemeralKeyBytes,
) -> Key {
    Key(IronwoodDomain::derive_ock(ovk, cv_net, &cmx.to_bytes(), ephemeral_key).0)
}

/// The hybrid note key `K` of an output.
pub(crate) fn note_key(
    native_key: &Key,
    ephemeral_key: &EphemeralKeyBytes,
    contribution: &HybridContribution,
    cmx: &ExtractedNoteCommitment,
    binding: &Binding,
) -> Key {
    Key(hash(
        NOTE_KEY_PERSONALIZATION,
        &[
            &native_key.0,
            ephemeral_key.as_ref(),
            &contribution.0,
            &cmx.to_bytes(),
            &binding.entry_hash,
            &binding.context_hash,
        ],
    ))
}

/// The hybrid outgoing cipher key `ock'` of an output, bound to `ZTxIdIrnPaylLeaf`.
pub(crate) fn ock(ock: &Key, binding: &Binding) -> Key {
    Key(hash(
        OCK_PERSONALIZATION,
        &[&ock.0, &binding.entry_hash, &binding.context_hash],
    ))
}

/// Encrypts `plaintext` under `key` into `ciphertext`, which is `TAG_SIZE` bytes longer,
/// with the AEAD and nonce of normal note encryption.
fn seal(key: &Key, plaintext: &[u8], ciphertext: &mut [u8]) {
    debug_assert_eq!(ciphertext.len(), plaintext.len() + TAG_SIZE);
    let (body, tag) = ciphertext.split_at_mut(plaintext.len());
    body.copy_from_slice(plaintext);
    tag.copy_from_slice(
        &ChaCha20Poly1305::new_from_slice(&key.0)
            .expect("note encryption keys are 32 bytes")
            .encrypt_inout_detached((&NONCE).into(), &[], body.into())
            .expect("a note ciphertext is far below the AEAD's length limit"),
    );
}

/// Decrypts `ciphertext` under `key` into `plaintext`, which is `TAG_SIZE` bytes
/// shorter, or returns `None` if authentication fails.
fn open(key: &Key, ciphertext: &[u8], plaintext: &mut [u8]) -> Option<()> {
    debug_assert_eq!(ciphertext.len(), plaintext.len() + TAG_SIZE);
    let (body, tag) = ciphertext.split_at(plaintext.len());
    plaintext.copy_from_slice(body);
    ChaCha20Poly1305::new_from_slice(&key.0)
        .expect("note encryption keys are 32 bytes")
        .decrypt_inout_detached(
            (&NONCE).into(),
            &[],
            plaintext.into(),
            tag.try_into().expect("ciphertexts end with a 16-byte tag"),
        )
        .ok()
}

/// Decrypts a 52-byte compact note ciphertext under `key` (ChaCha20 starting at block 1,
/// skipping block 0 used for Poly1305 keying).
fn open_compact(key: &Key, compact_ciphertext: &[u8; COMPACT_NOTE_SIZE]) -> [u8; COMPACT_NOTE_SIZE] {
    let mut plaintext = *compact_ciphertext;
    let mut keystream = ChaCha20::new_from_slices(&key.0, &NONCE)
        .expect("note encryption keys are 32 bytes and nonces are 12 bytes");
    keystream.seek(64);
    keystream.apply_keystream(&mut plaintext);
    plaintext
}

/// Encrypts `note` and `memo`, whose ephemeral secret key is `esk`, for an output that
/// publishes `ephemeral_key` and `cmx`, under its hybrid note key. Returns
/// `encCiphertext` and the key, which [`encrypt_outgoing`] needs.
pub(crate) fn encrypt_note(
    note: &Note,
    memo: &[u8; 512],
    esk: &EphemeralSecretKey,
    ephemeral_key: &EphemeralKeyBytes,
    cmx: &ExtractedNoteCommitment,
    contribution: &HybridContribution,
    binding: &Binding,
) -> ([u8; ENC_CIPHERTEXT_SIZE], Key) {
    let native = native_key(
        IronwoodDomain::ka_agree_enc(esk, &IronwoodDomain::get_pk_d(note)),
        ephemeral_key,
    );
    let key = note_key(&native, ephemeral_key, contribution, cmx, binding);
    let mut enc_ciphertext = [0; ENC_CIPHERTEXT_SIZE];
    seal(
        &key,
        &IronwoodDomain::note_plaintext_bytes(note, memo).0,
        &mut enc_ciphertext,
    );
    (enc_ciphertext, key)
}

/// Encrypts `pk_d ‖ key` for `recipient` under the hybrid outgoing cipher key of the
/// output that `ovk` sends, with value commitment `cv_net`, note commitment `cmx` and
/// ephemeral key `ephemeral_key`. Returns `outCiphertext`.
pub(crate) fn encrypt_outgoing(
    ovk: &OutgoingViewingKey,
    cv_net: &ValueCommitment,
    cmx: &ExtractedNoteCommitment,
    ephemeral_key: &EphemeralKeyBytes,
    recipient: &Address,
    key: &Key,
    binding: &Binding,
) -> [u8; OUT_CIPHERTEXT_SIZE] {
    let hybrid_ock = ock(&native_ock(ovk, cv_net, cmx, ephemeral_key), binding);
    let mut plaintext = [0; OUT_PLAINTEXT_SIZE];
    plaintext[..PK_D_SIZE].copy_from_slice(&recipient.pk_d().to_bytes());
    plaintext[PK_D_SIZE..].copy_from_slice(&key.0);
    let mut out_ciphertext = [0; OUT_CIPHERTEXT_SIZE];
    seal(&hybrid_ock, &plaintext, &mut out_ciphertext);
    plaintext.zeroize();
    out_ciphertext
}

/// Decrypts `action`'s `encCiphertext` under `key`.
fn open_note<T>(key: &Key, action: &Action<T>) -> Option<NotePlaintextBytes> {
    let mut plaintext = NotePlaintextBytes([0; NOTE_PLAINTEXT_SIZE]);
    open(
        key,
        &action.encrypted_note().enc_ciphertext,
        &mut plaintext.0,
    )?;
    Some(plaintext)
}

/// Checks that `note` matches `ephemeral_key` and `cmx_bytes`, mirroring
/// `zcash_note_encryption`'s note validity check.
fn is_valid_note(note: &Note, ephemeral_key: &EphemeralKeyBytes, cmx_bytes: &[u8; 32]) -> bool {
    if &<[u8; 32]>::from(&IronwoodDomain::cmstar(note)) != cmx_bytes {
        return false;
    }
    match IronwoodDomain::derive_esk(note) {
        Some(derived_esk) => {
            IronwoodDomain::epk_bytes(&IronwoodDomain::ka_derive_public(note, &derived_esk))
                .ct_eq(ephemeral_key)
                .into()
        }
        None => true,
    }
}

fn try_open_full_with_key<T>(
    key: &Key,
    ivk: &PreparedIncomingViewingKey,
    action: &Action<T>,
    ephemeral_key: &EphemeralKeyBytes,
) -> Option<(Note, Address, [u8; 512])> {
    let plaintext = open_note(key, action)?;
    let domain = IronwoodDomain::for_action(action);
    let (note, to) = domain.parse_note_plaintext_without_memo_ivk(ivk, &plaintext.0)?;
    if !is_valid_note(&note, ephemeral_key, &action.cmx().to_bytes()) {
        return None;
    }
    let memo = domain.extract_memo(&plaintext);
    Some((note, to, memo))
}

fn try_open_compact_with_key(
    key: &Key,
    ivk: &PreparedIncomingViewingKey,
    action: &CompactAction,
    ephemeral_key: &EphemeralKeyBytes,
) -> Option<(Note, Address)> {
    let plaintext = open_compact(key, &action.enc_ciphertext);
    let domain = IronwoodDomain::for_compact_action(action);
    let (note, to) = domain.parse_note_plaintext_without_memo_ivk(ivk, &plaintext)?;
    if !is_valid_note(&note, ephemeral_key, &action.cmx.to_bytes()) {
        return None;
    }
    Some((note, to))
}

/// Trial-decrypts `action`'s Ironwood note under its hybrid note key, as the holder of
/// `ivk` derives it from the action's opaque `payload`, the scheme's `contribution`, and
/// `context`.
///
/// After decryption the checks of normal trial decryption apply: the note must be
/// addressed to `ivk`, and must re-derive the action's note commitment and ephemeral
/// key. Returns the note, its recipient and its memo, or `None` if any input differs
/// from the sender's or a check fails.
pub fn try_hybrid_note_decryption<T>(
    ivk: &PreparedIncomingViewingKey,
    action: &Action<T>,
    payload: &[u8],
    contribution: &HybridContribution,
    context: &HybridContext,
) -> Option<(Note, Address, [u8; 512])> {
    let ephemeral_key = EphemeralKeyBytes(action.encrypted_note().epk_bytes);
    let native = recipient_native_key(ivk, &ephemeral_key)?;
    let key = note_key(
        &native,
        &ephemeral_key,
        contribution,
        action.cmx(),
        &Binding::new(payload, context),
    );
    try_open_full_with_key(&key, ivk, action, &ephemeral_key)
}

/// Trial-decrypts a 148-byte [`CompactAction`] under its hybrid note key, using only the
/// compact action's 52-byte ciphertext prefix, `payload`, `contribution`, and `context`.
///
/// As with classical compact trial decryption, no Poly1305 tag is available in the
/// compact view; validity is confirmed by parsing the v3 note plaintext and checking that
/// it re-derives `cmx` and `ephemeral_key`.
pub fn try_compact_hybrid_note_decryption(
    ivk: &PreparedIncomingViewingKey,
    action: &CompactAction,
    payload: &[u8],
    contribution: &HybridContribution,
    context: &HybridContext,
) -> Option<(Note, Address)> {
    let ephemeral_key = &action.ephemeral_key;
    let native = recipient_native_key(ivk, ephemeral_key)?;
    let key = note_key(
        &native,
        ephemeral_key,
        contribution,
        &action.cmx,
        &Binding::new(payload, context),
    );
    try_open_compact_with_key(&key, ivk, action, ephemeral_key)
}

/// Scans a full `action` with a single Pallas ECDH agreement: computes
/// `native_key = KDF(ECDH(ivk, epk), epk)` once, tries hybrid decryption under `K` first,
/// and falls back to classical decryption under `native_key` on a miss.
///
/// Returns the note, recipient, memo, and which key opened the ciphertext.
pub fn try_hybrid_or_ecdh_note_decryption<T>(
    ivk: &PreparedIncomingViewingKey,
    action: &Action<T>,
    payload: &[u8],
    contribution: &HybridContribution,
    context: &HybridContext,
) -> Option<(Note, Address, [u8; 512], DecryptionKind)> {
    let ephemeral_key = EphemeralKeyBytes(action.encrypted_note().epk_bytes);
    let native = recipient_native_key(ivk, &ephemeral_key)?;
    let key = note_key(
        &native,
        &ephemeral_key,
        contribution,
        action.cmx(),
        &Binding::new(payload, context),
    );
    if let Some((note, to, memo)) = try_open_full_with_key(&key, ivk, action, &ephemeral_key) {
        return Some((note, to, memo, DecryptionKind::Hybrid));
    }
    try_open_full_with_key(&native, ivk, action, &ephemeral_key)
        .map(|(note, to, memo)| (note, to, memo, DecryptionKind::EcdhOnly))
}

/// Scans a 148-byte [`CompactAction`] with a single Pallas ECDH agreement: computes
/// `native_key = KDF(ECDH(ivk, epk), epk)` once, tries compact hybrid decryption under
/// `K` first, and falls back to classical compact decryption under `native_key` on a
/// miss.
///
/// Returns the note, recipient, and which key opened the ciphertext.
pub fn try_compact_hybrid_or_ecdh_note_decryption(
    ivk: &PreparedIncomingViewingKey,
    action: &CompactAction,
    payload: &[u8],
    contribution: &HybridContribution,
    context: &HybridContext,
) -> Option<(Note, Address, DecryptionKind)> {
    let ephemeral_key = &action.ephemeral_key;
    let native = recipient_native_key(ivk, ephemeral_key)?;
    let key = note_key(
        &native,
        ephemeral_key,
        contribution,
        &action.cmx,
        &Binding::new(payload, context),
    );
    if let Some((note, to)) = try_open_compact_with_key(&key, ivk, action, ephemeral_key) {
        return Some((note, to, DecryptionKind::Hybrid));
    }
    try_open_compact_with_key(&native, ivk, action, ephemeral_key)
        .map(|(note, to)| (note, to, DecryptionKind::EcdhOnly))
}

/// Recovers `action`'s Ironwood note, sent with the outgoing viewing key `ovk`, from its
/// hybrid `outCiphertext`, given the action's opaque `payload` and the scheme's
/// `context`.
///
/// The sender needs no [`HybridContribution`]: the outgoing plaintext holds the hybrid
/// note key `K`. Internally computes `ZTxIdIrnPaylLeaf(payload)` via
/// [`opaque_payload_leaf_hash`] and delegates to
/// [`try_hybrid_output_recovery_with_leaf_hash`].
pub fn try_hybrid_output_recovery<T>(
    ovk: &OutgoingViewingKey,
    action: &Action<T>,
    payload: &[u8],
    context: &HybridContext,
) -> Option<(Note, Address, [u8; 512])> {
    let leaf_hash: [u8; HASH_SIZE] = opaque_payload_leaf_hash(payload)
        .as_bytes()
        .try_into()
        .expect("the leaf hash is 32 bytes");
    try_hybrid_output_recovery_with_leaf_hash(ovk, action, &leaf_hash, context)
}

/// Recovers `action`'s Ironwood note, sent with the outgoing viewing key `ovk`, from its
/// hybrid `outCiphertext`, given the action's 32-byte `ZTxIdIrnPaylLeaf` `leaf_hash` and
/// the scheme's `context`.
///
/// This enables sender recovery even when the raw opaque payload bytes have been pruned
/// and only the per-action `ZTxIdIrnPaylLeaf` digest is retained.
pub fn try_hybrid_output_recovery_with_leaf_hash<T>(
    ovk: &OutgoingViewingKey,
    action: &Action<T>,
    leaf_hash: &[u8; 32],
    context: &HybridContext,
) -> Option<(Note, Address, [u8; 512])> {
    let ephemeral_key = EphemeralKeyBytes(action.encrypted_note().epk_bytes);
    let hybrid_ock = ock(
        &native_ock(ovk, action.cv_net(), action.cmx(), &ephemeral_key),
        &Binding::from_leaf_hash(leaf_hash, context),
    );
    let mut out_plaintext = OutPlaintextBytes([0; OUT_PLAINTEXT_SIZE]);
    let opened = open(
        &hybrid_ock,
        &action.encrypted_note().out_ciphertext,
        &mut out_plaintext.0,
    );
    let pk_d = opened.and_then(|()| IronwoodDomain::extract_pk_d(&out_plaintext));
    let key = Key(out_plaintext.0[PK_D_SIZE..]
        .try_into()
        .expect("an outgoing plaintext ends with a note key"));
    out_plaintext.0.zeroize();
    let pk_d = pk_d?;
    let plaintext = open_note(&key, action)?;

    let domain = IronwoodDomain::for_action(action);
    let (note, to) = domain.parse_note_plaintext_without_memo_ovk(&pk_d, &plaintext)?;
    let memo = domain.extract_memo(&plaintext);
    if !is_valid_note(&note, &ephemeral_key, &action.cmx().to_bytes()) {
        return None;
    }
    Some((note, to, memo))
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::backend::prelude::*;
    use alloc::{vec, vec::Vec};

    use rand::{SeedableRng, rngs::StdRng};
    use zcash_note_encryption::{
        Domain, ENC_CIPHERTEXT_SIZE, EphemeralKeyBytes, OUT_CIPHERTEXT_SIZE,
        try_compact_note_decryption, try_note_decryption, try_output_recovery_with_ovk,
    };

    use super::{
        Binding, DecryptionKind, HYBRID_CONTRIBUTION_SIZE, HybridContext, HybridContextTooLong,
        HybridContribution, KEY_SIZE, Key, MAX_HYBRID_CONTEXT_LEN, encrypt_note, encrypt_outgoing,
        note_key, ock, try_compact_hybrid_note_decryption,
        try_compact_hybrid_or_ecdh_note_decryption, try_hybrid_note_decryption,
        try_hybrid_or_ecdh_note_decryption, try_hybrid_output_recovery,
        try_hybrid_output_recovery_with_leaf_hash,
    };
    use crate::{
        Address, Note,
        action::Action,
        bundle::commitments::opaque_payload_leaf_hash,
        keys::{
            Diversifier, FullViewingKey, OutgoingViewingKey, PreparedIncomingViewingKey, Scope,
            SpendingKey,
        },
        note::{ExtractedNoteCommitment, NoteVersion, Nullifier, Rho, TransmittedNoteCiphertext},
        note_encryption::{CompactAction, IronwoodDomain, IronwoodNoteEncryption},
        primitives::redpallas,
        value::{NoteValue, ValueCommitTrapdoor, ValueCommitment, ValueSum},
    };

    const KAT_NATIVE_KEY: [u8; KEY_SIZE] = [0x01; KEY_SIZE];
    const KAT_EPHEMERAL_KEY: [u8; 32] = [0x02; 32];
    const KAT_CONTRIBUTION: [u8; HYBRID_CONTRIBUTION_SIZE] = [0x03; HYBRID_CONTRIBUTION_SIZE];
    const KAT_CMX: [u8; 32] = [0x04; 32];
    const KAT_ENTRY: [u8; 3] = [0x05; 3];
    const KAT_CONTEXT: [u8; 2] = [0x06; 2];
    const KAT_OCK: [u8; KEY_SIZE] = [0x07; KEY_SIZE];
    /// `H("ZTxIdIrnPaylLeaf", KAT_ENTRY)`.
    const KAT_ENTRY_HASH: &str = "8441c36025a51e164bfed372d960a1907fa74df442be528e7389d6ab38a10bb6";
    /// `H("ZcashIwDlvHybCtx", KAT_CONTEXT)`.
    const KAT_CONTEXT_HASH: &str =
        "18fc7ebf4068117970f42b8dc62d09697e30b4a1d9f1b591730f66117e760a77";
    /// `H("ZcashIwDlvHybCtx", "")`.
    const EMPTY_CONTEXT_HASH: &str =
        "59f35fdc8c34b508180659ab8df34b9f68b8e0ea63284f0a1b8cc6651f6ccb35";
    /// The hybrid note key `K` of the known-answer inputs.
    const KAT_NOTE_KEY: &str = "e94803f835003591f5087a2dd61c6e2abae806c6cb7450921ed81e6aa72b6b20";
    /// The hybrid outgoing cipher key `ock'` of the known-answer inputs.
    const KAT_HYBRID_OCK: &str = "96a188b70e4283d82625d961211a85a60233a78a96368cb3fd0688846a5f908e";

    const VALUE: u64 = 5;
    const CONTRIBUTION: [u8; HYBRID_CONTRIBUTION_SIZE] = [0x33; HYBRID_CONTRIBUTION_SIZE];
    const ENTRY_LEN: usize = 48;
    const ENTRY_FILL: u8 = 0x44;
    const CONTEXT: &[u8] = b"ironwood-hybrid-mlkem768-v1";
    const MEMO: [u8; 512] = [0x55; 512];

    fn kat_binding() -> Binding {
        Binding::new(
            &KAT_ENTRY,
            &HybridContext::new(KAT_CONTEXT.to_vec()).unwrap(),
        )
    }

    #[test]
    fn hybrid_keys_match_known_answers() {
        let binding = kat_binding();
        assert_eq!(hex::encode(binding.entry_hash), KAT_ENTRY_HASH);
        assert_eq!(hex::encode(binding.context_hash), KAT_CONTEXT_HASH);
        assert_eq!(
            hex::encode(Binding::new(&KAT_ENTRY, &HybridContext::default()).context_hash),
            EMPTY_CONTEXT_HASH
        );

        let key = note_key(
            &Key(KAT_NATIVE_KEY),
            &EphemeralKeyBytes(KAT_EPHEMERAL_KEY),
            &HybridContribution::from_bytes(KAT_CONTRIBUTION),
            &ExtractedNoteCommitment::from_bytes(&KAT_CMX).unwrap(),
            &binding,
        );
        assert_eq!(hex::encode(key.as_bytes()), KAT_NOTE_KEY);
        assert_eq!(
            hex::encode(ock(&Key(KAT_OCK), &binding).as_bytes()),
            KAT_HYBRID_OCK
        );
    }

    #[test]
    fn contexts_are_bounded() {
        let at_bound = vec![0; MAX_HYBRID_CONTEXT_LEN];
        assert_eq!(
            HybridContext::new(at_bound.clone()).unwrap().as_bytes(),
            &at_bound[..]
        );
        assert_eq!(
            HybridContext::new(vec![0; MAX_HYBRID_CONTEXT_LEN + 1]),
            Err(HybridContextTooLong {
                len: MAX_HYBRID_CONTEXT_LEN + 1
            })
        );
    }

    #[test]
    fn secrets_are_cleared_and_not_printed() {
        fn assert_cleanup<T: zeroize::ZeroizeOnDrop>() {}
        assert_cleanup::<HybridContribution>();
        assert_cleanup::<Key>();
        assert_eq!(
            alloc::format!("{:?}", HybridContribution::from_bytes(CONTRIBUTION)),
            "HybridContribution(..)"
        );
    }

    struct Party {
        ivk: PreparedIncomingViewingKey,
        ovk: OutgoingViewingKey,
        address: Address,
    }

    fn party(seed: u8) -> Party {
        let fvk = FullViewingKey::from(&SpendingKey::from_bytes([seed; 32]).unwrap());
        Party {
            ivk: PreparedIncomingViewingKey::new(&fvk.to_ivk(Scope::External)),
            ovk: fvk.to_ovk(Scope::External),
            address: fvk.address(Diversifier::from_bytes(Default::default()), Scope::External),
        }
    }

    fn payload(fill: u8) -> Vec<u8> {
        vec![fill; ENTRY_LEN]
    }

    fn context() -> HybridContext {
        HybridContext::new(CONTEXT.to_vec()).unwrap()
    }

    fn contribution() -> HybridContribution {
        HybridContribution::from_bytes(CONTRIBUTION)
    }

    fn binding() -> Binding {
        Binding::new(&payload(ENTRY_FILL), &context())
    }

    struct Sent {
        nf_old: Nullifier,
        note: Note,
        ephemeral_key: EphemeralKeyBytes,
        cmx: ExtractedNoteCommitment,
        cv_net: ValueCommitment,
    }

    fn send(to: &Address, seed: u8) -> Sent {
        let mut rng = StdRng::from_seed([seed; 32]);
        let nf_old = Nullifier::dummy(&mut rng);
        let note = Note::new(
            *to,
            NoteValue::from_raw(VALUE),
            Rho::from_nf_old(nf_old),
            NoteVersion::V3,
            &mut rng,
        );
        let esk = IronwoodDomain::derive_esk(&note).unwrap();
        Sent {
            nf_old,
            note,
            ephemeral_key: IronwoodDomain::epk_bytes(&IronwoodDomain::ka_derive_public(
                &note, &esk,
            )),
            cmx: ExtractedNoteCommitment::from(note.commitment()),
            cv_net: ValueCommitment::derive(
                ValueSum::from_raw(i64::try_from(VALUE).unwrap()),
                ValueCommitTrapdoor::zero(),
            ),
        }
    }

    fn action(
        sent: &Sent,
        ephemeral_key: &EphemeralKeyBytes,
        cmx: ExtractedNoteCommitment,
        enc_ciphertext: [u8; ENC_CIPHERTEXT_SIZE],
        out_ciphertext: [u8; OUT_CIPHERTEXT_SIZE],
    ) -> Action<()> {
        Action::from_parts(
            sent.nf_old,
            redpallas::VerificationKey::dummy(),
            cmx,
            TransmittedNoteCiphertext {
                epk_bytes: ephemeral_key.0,
                enc_ciphertext,
                out_ciphertext,
            },
            sent.cv_net.clone(),
            (),
        )
        .unwrap()
    }

    fn hybrid_action(sent: &Sent, from: Option<&Party>, binding: &Binding) -> Action<()> {
        let esk = IronwoodDomain::derive_esk(&sent.note).unwrap();
        let (enc_ciphertext, key) = encrypt_note(
            &sent.note,
            &MEMO,
            &esk,
            &sent.ephemeral_key,
            &sent.cmx,
            &contribution(),
            binding,
        );
        let out_ciphertext = match from {
            Some(from) => encrypt_outgoing(
                &from.ovk,
                &sent.cv_net,
                &sent.cmx,
                &sent.ephemeral_key,
                &sent.note.recipient(),
                &key,
                binding,
            ),
            None => [0x99; OUT_CIPHERTEXT_SIZE],
        };
        action(
            sent,
            &sent.ephemeral_key,
            sent.cmx,
            enc_ciphertext,
            out_ciphertext,
        )
    }

    fn ecdh_action(sent: &Sent, from: &Party, seed: u8) -> Action<()> {
        let mut rng = StdRng::from_seed([seed; 32]);
        let encryptor = IronwoodNoteEncryption::new(Some(from.ovk.clone()), sent.note, MEMO);
        let encrypted_note = TransmittedNoteCiphertext {
            epk_bytes: IronwoodDomain::epk_bytes(encryptor.epk()).0,
            enc_ciphertext: encryptor.encrypt_note_plaintext(),
            out_ciphertext: encryptor.encrypt_outgoing_plaintext(
                &sent.cv_net,
                &sent.cmx,
                &mut rng,
            ),
        };
        Action::from_parts(
            sent.nf_old,
            redpallas::VerificationKey::dummy(),
            sent.cmx,
            encrypted_note,
            sent.cv_net.clone(),
            (),
        )
        .unwrap()
    }

    #[test]
    fn hybrid_notes_open_only_with_the_senders_inputs() {
        let (to, from) = (party(1), party(2));
        let sent = send(&to.address, 1);
        let action = hybrid_action(&sent, Some(&from), &binding());
        let payload = payload(ENTRY_FILL);
        let leaf_hash: [u8; 32] = opaque_payload_leaf_hash(&payload)
            .as_bytes()
            .try_into()
            .unwrap();

        assert_eq!(
            try_hybrid_note_decryption(&to.ivk, &action, &payload, &contribution(), &context()),
            Some((sent.note, to.address, MEMO))
        );
        assert_eq!(
            try_hybrid_output_recovery(&from.ovk, &action, &payload, &context()),
            Some((sent.note, to.address, MEMO))
        );
        assert_eq!(
            try_hybrid_output_recovery_with_leaf_hash(&from.ovk, &action, &leaf_hash, &context()),
            Some((sent.note, to.address, MEMO))
        );

        // Wrong contribution.
        let mut other = CONTRIBUTION;
        other[0] ^= 1;
        assert!(
            try_hybrid_note_decryption(
                &to.ivk,
                &action,
                &payload,
                &HybridContribution::from_bytes(other),
                &context()
            )
            .is_none()
        );

        // Wrong context.
        let other_ctx = HybridContext::new(b"other-context".to_vec()).unwrap();
        assert!(
            try_hybrid_note_decryption(&to.ivk, &action, &payload, &contribution(), &other_ctx)
                .is_none()
        );
        assert!(try_hybrid_output_recovery(&from.ovk, &action, &payload, &other_ctx).is_none());
        assert!(
            try_hybrid_output_recovery_with_leaf_hash(&from.ovk, &action, &leaf_hash, &other_ctx)
                .is_none()
        );

        // Modified payload or leaf hash.
        let mut modified = payload.clone();
        modified[0] ^= 1;
        assert!(
            try_hybrid_note_decryption(&to.ivk, &action, &modified, &contribution(), &context())
                .is_none()
        );
        assert!(try_hybrid_output_recovery(&from.ovk, &action, &modified, &context()).is_none());
        let mut bad_leaf = leaf_hash;
        bad_leaf[0] ^= 1;
        assert!(
            try_hybrid_output_recovery_with_leaf_hash(&from.ovk, &action, &bad_leaf, &context())
                .is_none()
        );

        // Classical decryption and recovery fail on hybrid actions.
        let domain = IronwoodDomain::for_action(&action);
        assert!(try_note_decryption(&domain, &to.ivk, &action).is_none());
        assert!(
            try_output_recovery_with_ovk(
                &domain,
                &from.ovk,
                &action,
                action.cv_net(),
                &action.encrypted_note().out_ciphertext
            )
            .is_none()
        );
    }

    #[test]
    fn compact_hybrid_decryption_works_and_rejects_mismatches() {
        let (to, from) = (party(1), party(2));
        let sent = send(&to.address, 4);
        let full = hybrid_action(&sent, Some(&from), &binding());
        let compact = CompactAction::from(&full);
        let payload = payload(ENTRY_FILL);

        assert_eq!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &compact,
                &payload,
                &contribution(),
                &context()
            ),
            Some((sent.note, to.address))
        );

        // Wrong recipient, contribution, payload, or context all return None.
        let other_party = party(3);
        assert!(
            try_compact_hybrid_note_decryption(
                &other_party.ivk,
                &compact,
                &payload,
                &contribution(),
                &context()
            )
            .is_none()
        );
        let mut other_ss = CONTRIBUTION;
        other_ss[31] ^= 1;
        assert!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &compact,
                &payload,
                &HybridContribution::from_bytes(other_ss),
                &context()
            )
            .is_none()
        );
        let mut other_payload = payload.clone();
        other_payload[ENTRY_LEN - 1] ^= 1;
        assert!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &compact,
                &other_payload,
                &contribution(),
                &context()
            )
            .is_none()
        );
        assert!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &compact,
                &payload,
                &contribution(),
                &HybridContext::default()
            )
            .is_none()
        );

        // Tampered compact ciphertext byte fails note validity.
        let mut tampered_ct = compact.enc_ciphertext;
        tampered_ct[12] ^= 1;
        let tampered = CompactAction::from_parts(
            compact.nullifier(),
            compact.cmx(),
            compact.ephemeral_key.clone(),
            tampered_ct,
        );
        assert!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &tampered,
                &payload,
                &contribution(),
                &context()
            )
            .is_none()
        );

        // Classical compact decrypt returns None on hybrid action.
        assert!(
            try_compact_note_decryption(
                &IronwoodDomain::for_compact_action(&compact),
                &to.ivk,
                &compact
            )
            .is_none()
        );
    }

    #[test]
    fn single_ecdh_reuse_matches_naive_dual_call() {
        let (to, from, stranger) = (party(1), party(2), party(3));
        let sent_hybrid = send(&to.address, 10);
        let hybrid_act = hybrid_action(&sent_hybrid, Some(&from), &binding());
        let sent_ecdh = send(&to.address, 11);
        let ecdh_act = ecdh_action(&sent_ecdh, &from, 12);
        let sent_miss = send(&stranger.address, 13);
        let miss_act = hybrid_action(&sent_miss, Some(&from), &binding());
        let payload = payload(ENTRY_FILL);

        for (label, act, expected_kind) in [
            ("hybrid", &hybrid_act, Some(DecryptionKind::Hybrid)),
            ("ecdh", &ecdh_act, Some(DecryptionKind::EcdhOnly)),
            ("miss", &miss_act, None),
        ] {
            let naive_full =
                try_hybrid_note_decryption(&to.ivk, act, &payload, &contribution(), &context())
                    .map(|(n, a, m)| (n, a, m, DecryptionKind::Hybrid))
                    .or_else(|| {
                        try_note_decryption(&IronwoodDomain::for_action(act), &to.ivk, act)
                            .map(|(n, a, m)| (n, a, m, DecryptionKind::EcdhOnly))
                    });
            let reused_full = try_hybrid_or_ecdh_note_decryption(
                &to.ivk,
                act,
                &payload,
                &contribution(),
                &context(),
            );
            assert_eq!(reused_full, naive_full, "full mismatch on {label}");
            assert_eq!(
                reused_full.as_ref().map(|(_, _, _, k)| *k),
                expected_kind,
                "full kind mismatch on {label}"
            );

            let compact = CompactAction::from(act);
            let naive_compact = try_compact_hybrid_note_decryption(
                &to.ivk,
                &compact,
                &payload,
                &contribution(),
                &context(),
            )
            .map(|(n, a)| (n, a, DecryptionKind::Hybrid))
            .or_else(|| {
                try_compact_note_decryption(
                    &IronwoodDomain::for_compact_action(&compact),
                    &to.ivk,
                    &compact,
                )
                .map(|(n, a)| (n, a, DecryptionKind::EcdhOnly))
            });
            let reused_compact = try_compact_hybrid_or_ecdh_note_decryption(
                &to.ivk,
                &compact,
                &payload,
                &contribution(),
                &context(),
            );
            assert_eq!(reused_compact, naive_compact, "compact mismatch on {label}");
            assert_eq!(
                reused_compact.as_ref().map(|(_, _, k)| *k),
                expected_kind,
                "compact kind mismatch on {label}"
            );
        }

        // An undecodable epk (allowed in CompactAction::from_parts) returns None cleanly.
        let invalid_epk_compact = CompactAction::from_parts(
            sent_hybrid.nf_old,
            sent_hybrid.cmx,
            EphemeralKeyBytes([0u8; 32]),
            [0u8; 52],
        );
        assert!(
            try_compact_hybrid_note_decryption(
                &to.ivk,
                &invalid_epk_compact,
                &payload,
                &contribution(),
                &context(),
            )
            .is_none()
        );
        assert!(
            try_compact_hybrid_or_ecdh_note_decryption(
                &to.ivk,
                &invalid_epk_compact,
                &payload,
                &contribution(),
                &context(),
            )
            .is_none()
        );
    }

    #[test]
    fn tampered_ciphertexts_fail_recovery_and_decrypt() {
        let (to, from) = (party(1), party(2));
        let sent = send(&to.address, 20);
        let valid = hybrid_action(&sent, Some(&from), &binding());
        let note = valid.encrypted_note();
        let payload = payload(ENTRY_FILL);
        let leaf_hash: [u8; 32] = opaque_payload_leaf_hash(&payload)
            .as_bytes()
            .try_into()
            .unwrap();

        for position in [0, ENC_CIPHERTEXT_SIZE - 1] {
            let mut enc_ciphertext = note.enc_ciphertext;
            enc_ciphertext[position] ^= 1;
            let tampered = action(
                &sent,
                &sent.ephemeral_key,
                sent.cmx,
                enc_ciphertext,
                note.out_ciphertext,
            );
            assert!(
                try_hybrid_note_decryption(
                    &to.ivk,
                    &tampered,
                    &payload,
                    &contribution(),
                    &context()
                )
                .is_none()
            );
            assert!(
                try_hybrid_output_recovery(&from.ovk, &tampered, &payload, &context()).is_none()
            );
            assert!(
                try_hybrid_output_recovery_with_leaf_hash(
                    &from.ovk,
                    &tampered,
                    &leaf_hash,
                    &context()
                )
                .is_none()
            );
        }
        for position in [0, OUT_CIPHERTEXT_SIZE - 1] {
            let mut out_ciphertext = note.out_ciphertext;
            out_ciphertext[position] ^= 1;
            let tampered = action(
                &sent,
                &sent.ephemeral_key,
                sent.cmx,
                note.enc_ciphertext,
                out_ciphertext,
            );
            assert!(
                try_hybrid_output_recovery(&from.ovk, &tampered, &payload, &context()).is_none()
            );
            assert!(
                try_hybrid_output_recovery_with_leaf_hash(
                    &from.ovk,
                    &tampered,
                    &leaf_hash,
                    &context()
                )
                .is_none()
            );
        }
    }
}
