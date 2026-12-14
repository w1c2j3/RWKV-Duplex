#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duplex {

inline constexpr char kEncShardMagic[8] = {'R', 'W', 'K', 'V', 'D', 'P', 'E', '1'};
inline constexpr char kEncCkptMagic[8]  = {'R', 'W', 'K', 'V', 'P', 'W', 'E', '1'};
inline constexpr char kKeyRingMagic[4]  = {'D', 'K', 'R', '1'};

/**
 * Hardens the process against non-root ptrace attachment and core dumps
 * (`prctl(PR_SET_DUMPABLE, 0)` on Linux). Safe to call multiple times.
 */
void harden_process_memory() noexcept;

/**
 * Securely zeroes a memory buffer using OPENSSL_cleanse.
 */
void secure_zero(void* ptr, size_t len) noexcept;

/**
 * Computes SHA-256 digest of a byte slice.
 */
std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);

/**
 * In-memory KeyRing mapping sha256(wrapped_dek) -> 32-byte AES-256 DEK.
 * Keys are mlock()'d in RAM where permitted and wiped with OPENSSL_cleanse() on destruction.
 */
class KeyRing {
public:
    KeyRing() = default;
    ~KeyRing();

    KeyRing(const KeyRing&) = delete;
    KeyRing& operator=(const KeyRing&) = delete;

    /**
     * Loads a binary DKR1 key bundle from an open file descriptor (e.g. fd 0 / stdin
     * piped over SSH). Format: "DKR1" (4B) + uint32 count + count * (sha256[32] + dek[32]).
     */
    void load_from_fd(int fd);

    /**
     * Directly registers a (wrapped_dek_sha256 -> dek_32) pair (useful for unit tests).
     */
    void add_key(const std::array<uint8_t, 32>& wrapped_dek_hash, const std::array<uint8_t, 32>& dek);

    /**
     * Looks up the 32-byte DEK matching `wrapped_dek`. Returns nullptr if absent.
     */
    const uint8_t* find_dek_for_wrapped(const uint8_t* wrapped_dek, size_t wrapped_len) const;

    size_t size() const noexcept { return keys_.size(); }
    bool empty() const noexcept { return keys_.empty(); }

private:
    struct Array32Hash {
        size_t operator()(const std::array<uint8_t, 32>& a) const noexcept;
    };
    struct LockedDek {
        std::array<uint8_t, 32> bytes{};
        bool locked = false;
    };
    std::unordered_map<std::array<uint8_t, 32>, LockedDek, Array32Hash> keys_;
};

/**
 * Decrypts one AES-256-GCM ciphertext block + 16-byte tag into `plaintext_out`.
 * Throws std::runtime_error on authentication failure.
 */
void aes256_gcm_decrypt(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad,
    size_t aad_len,
    const uint8_t* ciphertext,
    size_t ciphertext_len,
    const uint8_t tag[16],
    std::vector<uint8_t>& plaintext_out
);

/**
 * Encrypts one plaintext buffer with AES-256-GCM, producing ciphertext + 16-byte tag.
 */
void aes256_gcm_encrypt(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad,
    size_t aad_len,
    const uint8_t* plaintext,
    size_t plaintext_len,
    std::vector<uint8_t>& ciphertext_out,
    uint8_t tag_out[16]
);

/**
 * Derives per-sample 12-byte AES-GCM nonce = base_nonce XOR little-endian sample_index in bytes [4..11].
 */
void derive_sample_nonce(const uint8_t base_nonce[12], uint64_t sample_index, uint8_t out_nonce[12]) noexcept;

/**
 * Encrypts a plaintext checkpoint in RAM (written by `export_fn(memfd_path)` into an
 * anonymous Linux memfd that NEVER touches disk) with a fresh random AES-256-GCM DEK
 * wrapped by `pubkey_pem_path` (RSA-OAEP-SHA256), and writes ONLY `out_enc_path` (RWKVPWE1) to disk.
 */
void export_encrypted_checkpoint_zero_disk(
    const std::string& pubkey_pem_path,
    const std::string& out_enc_path,
    const std::function<void(const std::string& mem_path)>& export_fn
);

/**
 * Checks whether `path` begins with the RWKVPWE1 encrypted checkpoint magic.
 */
bool is_encrypted_checkpoint_file(const std::string& path);

/**
 * Transparently loads either a plaintext `.pth` checkpoint or an AES-256-GCM encrypted
 * `RWKVPWE1` `.pth.enc` checkpoint (using `keyring`), staging decrypted bytes ONLY inside
 * a 0700 RAM-backed `/dev/shm` directory and immediately zero-wiping + unlinking after
 * `load_fn(stage_path)` returns or throws.
 */
void load_checkpoint_maybe_encrypted_zero_disk(
    const std::string& path,
    const KeyRing* keyring,
    const std::function<void(const std::string& pth_path)>& load_fn
);

} // namespace duplex
