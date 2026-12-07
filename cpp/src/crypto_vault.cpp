#include "duplex/crypto_vault.hpp"

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/rsa.h>
#include <openssl/sha.h>

#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace duplex {
namespace {

std::string openssl_last_error() {
    unsigned long err = ERR_get_error();
    if (err == 0) return "unknown OpenSSL error";
    char buf[256];
    ERR_error_string_n(err, buf, sizeof(buf));
    return std::string(buf);
}

bool read_exact_fd(int fd, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

std::string random_hex_16() {
    uint8_t b[16];
    if (RAND_bytes(b, sizeof(b)) != 1) {
        throw std::runtime_error("crypto_vault: RAND_bytes failed");
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        s[2 * i] = kHex[b[i] >> 4];
        s[2 * i + 1] = kHex[b[i] & 0x0F];
    }
    return s;
}

void wipe_and_unlink(const std::string& p) noexcept {
    if (p.empty()) return;
    try {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        if (!ec && sz > 0) {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            if (f) {
                std::vector<char> zeros(std::min<size_t>(static_cast<size_t>(sz), 1024 * 1024), 0);
                uint64_t rem = sz;
                while (rem > 0) {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, zeros.size()));
                    f.write(zeros.data(), static_cast<std::streamsize>(n));
                    rem -= n;
                }
                f.flush();
            }
        }
        std::filesystem::remove(p, ec);
    } catch (...) {
    }
}

std::vector<uint8_t> rsa_oaep_wrap_dek(
    const std::string& pubkey_pem_path,
    const uint8_t dek[32]
) {
    FILE* fp = std::fopen(pubkey_pem_path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("crypto_vault: cannot open public key PEM: " + pubkey_pem_path);
    }
    EVP_PKEY* raw_pkey = PEM_read_PUBKEY(fp, nullptr, nullptr, nullptr);
    std::fclose(fp);
    if (!raw_pkey) {
        throw std::runtime_error("crypto_vault: PEM_read_PUBKEY failed: " + openssl_last_error());
    }
    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> pkey(raw_pkey, &EVP_PKEY_free);

    std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> ctx(
        EVP_PKEY_CTX_new(pkey.get(), nullptr), &EVP_PKEY_CTX_free
    );
    if (!ctx) {
        throw std::runtime_error("crypto_vault: EVP_PKEY_CTX_new failed");
    }
    if (EVP_PKEY_encrypt_init(ctx.get()) <= 0 ||
        EVP_PKEY_CTX_set_rsa_padding(ctx.get(), RSA_PKCS1_OAEP_PADDING) <= 0 ||
        EVP_PKEY_CTX_set_rsa_oaep_md(ctx.get(), EVP_sha256()) <= 0 ||
        EVP_PKEY_CTX_set_rsa_mgf1_md(ctx.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("crypto_vault: RSA-OAEP-SHA256 init failed: " + openssl_last_error());
    }
    size_t out_len = 0;
    if (EVP_PKEY_encrypt(ctx.get(), nullptr, &out_len, dek, 32) <= 0 || out_len == 0) {
        throw std::runtime_error("crypto_vault: RSA-OAEP size query failed: " + openssl_last_error());
    }
    std::vector<uint8_t> wrapped(out_len);
    if (EVP_PKEY_encrypt(ctx.get(), wrapped.data(), &out_len, dek, 32) <= 0) {
        throw std::runtime_error("crypto_vault: RSA-OAEP encrypt failed: " + openssl_last_error());
    }
    wrapped.resize(out_len);
    return wrapped;
}

} // namespace

void harden_process_memory() noexcept {
    ::prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
}

void secure_zero(void* ptr, size_t len) noexcept {
    if (ptr && len > 0) {
        OPENSSL_cleanse(ptr, len);
    }
}

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    std::array<uint8_t, 32> digest{};
    SHA256(data, len, digest.data());
    return digest;
}

size_t KeyRing::Array32Hash::operator()(const std::array<uint8_t, 32>& a) const noexcept {
    size_t h = 1469598103934665603ULL;
    for (uint8_t b : a) {
        h ^= static_cast<size_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

KeyRing::~KeyRing() {
    for (auto& kv : keys_) {
        secure_zero(kv.second.bytes.data(), kv.second.bytes.size());
        if (kv.second.locked) {
            ::munlock(kv.second.bytes.data(), kv.second.bytes.size());
        }
    }
    keys_.clear();
}

void KeyRing::add_key(
    const std::array<uint8_t, 32>& wrapped_dek_hash,
    const std::array<uint8_t, 32>& dek
) {
    auto& slot = keys_[wrapped_dek_hash];
    slot.bytes = dek;
    slot.locked = (::mlock(slot.bytes.data(), slot.bytes.size()) == 0);
}

void KeyRing::load_from_fd(int fd) {
    harden_process_memory();
    char magic[4];
    if (!read_exact_fd(fd, magic, sizeof(magic)) ||
        std::memcmp(magic, kKeyRingMagic, sizeof(kKeyRingMagic)) != 0) {
        throw std::runtime_error("KeyRing::load_from_fd: invalid DKR1 header on key fd");
    }
    uint32_t count = 0;
    if (!read_exact_fd(fd, &count, sizeof(count)) || count > 65536U) {
        throw std::runtime_error("KeyRing::load_from_fd: invalid key count");
    }
    for (uint32_t i = 0; i < count; ++i) {
        std::array<uint8_t, 32> h{};
        std::array<uint8_t, 32> dek{};
        if (!read_exact_fd(fd, h.data(), 32) || !read_exact_fd(fd, dek.data(), 32)) {
            secure_zero(dek.data(), dek.size());
            throw std::runtime_error("KeyRing::load_from_fd: truncated key entry");
        }
        add_key(h, dek);
        secure_zero(dek.data(), dek.size());
    }
}

const uint8_t* KeyRing::find_dek_for_wrapped(
    const uint8_t* wrapped_dek,
    size_t wrapped_len
) const {
    const auto h = sha256_bytes(wrapped_dek, wrapped_len);
    const auto it = keys_.find(h);
    if (it == keys_.end()) return nullptr;
    return it->second.bytes.data();
}

void derive_sample_nonce(
    const uint8_t base_nonce[12],
    uint64_t sample_index,
    uint8_t out_nonce[12]
) noexcept {
    std::memcpy(out_nonce, base_nonce, 12);
    for (int i = 0; i < 8; ++i) {
        out_nonce[4 + i] ^= static_cast<uint8_t>((sample_index >> (8 * i)) & 0xFFU);
    }
}

void aes256_gcm_encrypt(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad,
    size_t aad_len,
    const uint8_t* plaintext,
    size_t plaintext_len,
    std::vector<uint8_t>& ciphertext_out,
    uint8_t tag_out[16]
) {
    std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)> ctx(
        EVP_CIPHER_CTX_new(), &EVP_CIPHER_CTX_free
    );
    if (!ctx) throw std::runtime_error("aes256_gcm_encrypt: EVP_CIPHER_CTX_new failed");

    if (EVP_EncryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1 ||
        EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) != 1 ||
        EVP_EncryptInit_ex(ctx.get(), nullptr, nullptr, key, nonce) != 1) {
        throw std::runtime_error("aes256_gcm_encrypt: init failed: " + openssl_last_error());
    }
    int out_len = 0;
    if (aad && aad_len > 0) {
        if (EVP_EncryptUpdate(ctx.get(), nullptr, &out_len, aad, static_cast<int>(aad_len)) != 1) {
            throw std::runtime_error("aes256_gcm_encrypt: AAD update failed");
        }
    }
    ciphertext_out.resize(plaintext_len);
    size_t total = 0;
    constexpr size_t kChunk = 16U * 1024U * 1024U;
    while (total < plaintext_len) {
        const size_t n = std::min(kChunk, plaintext_len - total);
        int chunk_out = 0;
        if (EVP_EncryptUpdate(
                ctx.get(), ciphertext_out.data() + total, &chunk_out,
                plaintext + total, static_cast<int>(n)
            ) != 1) {
            throw std::runtime_error("aes256_gcm_encrypt: EncryptUpdate failed");
        }
        total += static_cast<size_t>(chunk_out);
    }
    int final_len = 0;
    if (EVP_EncryptFinal_ex(ctx.get(), ciphertext_out.data() + total, &final_len) != 1) {
        throw std::runtime_error("aes256_gcm_encrypt: EncryptFinal failed");
    }
    ciphertext_out.resize(total + static_cast<size_t>(final_len));
    if (EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_GET_TAG, 16, tag_out) != 1) {
        throw std::runtime_error("aes256_gcm_encrypt: GET_TAG failed");
    }
}

void aes256_gcm_decrypt(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad,
    size_t aad_len,
    const uint8_t* ciphertext,
    size_t ciphertext_len,
    const uint8_t tag[16],
    std::vector<uint8_t>& plaintext_out
) {
    std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)> ctx(
        EVP_CIPHER_CTX_new(), &EVP_CIPHER_CTX_free
    );
    if (!ctx) throw std::runtime_error("aes256_gcm_decrypt: EVP_CIPHER_CTX_new failed");

    if (EVP_DecryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1 ||
        EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) != 1 ||
        EVP_DecryptInit_ex(ctx.get(), nullptr, nullptr, key, nonce) != 1) {
        throw std::runtime_error("aes256_gcm_decrypt: init failed: " + openssl_last_error());
    }
    int out_len = 0;
    if (aad && aad_len > 0) {
        if (EVP_DecryptUpdate(ctx.get(), nullptr, &out_len, aad, static_cast<int>(aad_len)) != 1) {
            throw std::runtime_error("aes256_gcm_decrypt: AAD update failed");
        }
    }
    plaintext_out.resize(ciphertext_len);
    size_t total = 0;
    constexpr size_t kChunk = 16U * 1024U * 1024U;
    while (total < ciphertext_len) {
        const size_t n = std::min(kChunk, ciphertext_len - total);
        int chunk_out = 0;
        if (EVP_DecryptUpdate(
                ctx.get(), plaintext_out.data() + total, &chunk_out,
                ciphertext + total, static_cast<int>(n)
            ) != 1) {
            secure_zero(plaintext_out.data(), plaintext_out.size());
            plaintext_out.clear();
            throw std::runtime_error("aes256_gcm_decrypt: DecryptUpdate failed");
        }
        total += static_cast<size_t>(chunk_out);
    }
    if (EVP_CIPHER_CTX_ctrl(
            ctx.get(), EVP_CTRL_GCM_SET_TAG, 16, const_cast<uint8_t*>(tag)
        ) != 1) {
        secure_zero(plaintext_out.data(), plaintext_out.size());
        plaintext_out.clear();
        throw std::runtime_error("aes256_gcm_decrypt: SET_TAG failed");
    }
    int final_len = 0;
    if (EVP_DecryptFinal_ex(ctx.get(), plaintext_out.data() + total, &final_len) != 1) {
        secure_zero(plaintext_out.data(), plaintext_out.size());
        plaintext_out.clear();
        throw std::runtime_error("aes256_gcm_decrypt: GCM authentication tag verification failed (wrong key or tampered data)");
    }
    plaintext_out.resize(total + static_cast<size_t>(final_len));
}

void export_encrypted_checkpoint_zero_disk(
    const std::string& pubkey_pem_path,
    const std::string& out_enc_path,
    const std::function<void(const std::string& mem_path)>& export_fn
) {
    harden_process_memory();

    // Stage transient plaintext strictly on RAM-backed tmpfs (/dev/shm) inside a 0700 private dir,
    // never touching the SSD; wipe and unlink immediately after reading into RAM.
    const std::string shm_dir = "/dev/shm/.dpx_" + std::to_string(::getpid()) + "_" + random_hex_16();
    if (::mkdir(shm_dir.c_str(), 0700) != 0) {
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: mkdir on /dev/shm failed");
    }
    const std::string stage_path = shm_dir + "/ckpt.pth";
    struct ShmGuard {
        std::string dir;
        std::string file;
        ~ShmGuard() {
            wipe_and_unlink(file);
            wipe_and_unlink(file + ".tmp");
            ::rmdir(dir.c_str());
        }
    } guard{shm_dir, stage_path};

    const mode_t old_umask = ::umask(0077);
    try {
        export_fn(stage_path);
    } catch (...) {
        ::umask(old_umask);
        throw;
    }
    ::umask(old_umask);

    std::ifstream ifs(stage_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: failed reading staged checkpoint");
    }
    const std::streamoff size_off = ifs.tellg();
    if (size_off <= 0) {
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: exported checkpoint is empty");
    }
    const uint64_t plain_size = static_cast<uint64_t>(size_off);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> plain(static_cast<size_t>(plain_size));
    ifs.read(reinterpret_cast<char*>(plain.data()), size_off);
    ifs.close();
    // Wipe tmpfs copy immediately before encryption even begins
    wipe_and_unlink(stage_path);
    if (!ifs) {
        secure_zero(plain.data(), plain.size());
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: short read on staged checkpoint");
    }

    uint8_t dek[32];
    uint8_t nonce[12];
    if (RAND_bytes(dek, sizeof(dek)) != 1 || RAND_bytes(nonce, sizeof(nonce)) != 1) {
        secure_zero(plain.data(), plain.size());
        secure_zero(dek, sizeof(dek));
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: RAND_bytes failed");
    }

    std::vector<uint8_t> wrapped = rsa_oaep_wrap_dek(pubkey_pem_path, dek);
    uint8_t aad[16];
    std::memcpy(aad, kEncCkptMagic, 8);
    std::memcpy(aad + 8, &plain_size, 8);

    std::vector<uint8_t> cipher;
    uint8_t tag[16];
    try {
        aes256_gcm_encrypt(dek, nonce, aad, sizeof(aad), plain.data(), plain.size(), cipher, tag);
    } catch (...) {
        secure_zero(plain.data(), plain.size());
        secure_zero(dek, sizeof(dek));
        throw;
    }
    secure_zero(plain.data(), plain.size());
    secure_zero(dek, sizeof(dek));

    std::ofstream ofs(out_enc_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: cannot open " + out_enc_path);
    }
    const uint32_t version = 1;
    const uint32_t wrapped_len = static_cast<uint32_t>(wrapped.size());
    const uint32_t reserved = 0;
    ofs.write(kEncCkptMagic, 8);
    ofs.write(reinterpret_cast<const char*>(&version), 4);
    ofs.write(reinterpret_cast<const char*>(&wrapped_len), 4);
    ofs.write(reinterpret_cast<const char*>(&plain_size), 8);
    ofs.write(reinterpret_cast<const char*>(nonce), 12);
    ofs.write(reinterpret_cast<const char*>(&reserved), 4);
    ofs.write(reinterpret_cast<const char*>(wrapped.data()), static_cast<std::streamsize>(wrapped.size()));
    ofs.write(reinterpret_cast<const char*>(cipher.data()), static_cast<std::streamsize>(cipher.size()));
    ofs.write(reinterpret_cast<const char*>(tag), 16);
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("export_encrypted_checkpoint_zero_disk: write failed for " + out_enc_path);
    }
}

bool is_encrypted_checkpoint_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[8] = {};
    ifs.read(magic, 8);
    return ifs.gcount() == 8 && std::memcmp(magic, kEncCkptMagic, 8) == 0;
}

void load_checkpoint_maybe_encrypted_zero_disk(
    const std::string& path,
    const KeyRing* keyring,
    const std::function<void(const std::string& pth_path)>& load_fn
) {
    if (!is_encrypted_checkpoint_file(path)) {
        load_fn(path);
        return;
    }
    harden_process_memory();
    if (!keyring) {
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: encrypted checkpoint requires KeyRing (--key-fd): " + path);
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: cannot open " + path);
    }
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t wrapped_len = 0;
    uint64_t plain_size = 0;
    uint8_t nonce[12] = {};
    uint32_t reserved = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&version), 4);
    ifs.read(reinterpret_cast<char*>(&wrapped_len), 4);
    ifs.read(reinterpret_cast<char*>(&plain_size), 8);
    ifs.read(reinterpret_cast<char*>(nonce), 12);
    ifs.read(reinterpret_cast<char*>(&reserved), 4);
    if (!ifs || std::memcmp(magic, kEncCkptMagic, 8) != 0 || version != 1 || wrapped_len == 0 || plain_size == 0) {
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: invalid RWKVPWE1 header in " + path);
    }

    std::vector<uint8_t> wrapped(wrapped_len);
    ifs.read(reinterpret_cast<char*>(wrapped.data()), static_cast<std::streamsize>(wrapped_len));
    std::vector<uint8_t> cipher(static_cast<size_t>(plain_size));
    ifs.read(reinterpret_cast<char*>(cipher.data()), static_cast<std::streamsize>(plain_size));
    uint8_t tag[16] = {};
    ifs.read(reinterpret_cast<char*>(tag), 16);
    if (!ifs) {
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: truncated RWKVPWE1 file " + path);
    }

    const uint8_t* dek = keyring->find_dek_for_wrapped(wrapped.data(), wrapped.size());
    if (!dek) {
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: no matching DEK in KeyRing for " + path);
    }

    uint8_t aad[16];
    std::memcpy(aad, kEncCkptMagic, 8);
    std::memcpy(aad + 8, &plain_size, 8);

    std::vector<uint8_t> plain;
    aes256_gcm_decrypt(dek, nonce, aad, sizeof(aad), cipher.data(), cipher.size(), tag, plain);
    cipher.clear();
    cipher.shrink_to_fit();

    const std::string shm_dir = "/dev/shm/.dpx_ld_" + std::to_string(::getpid()) + "_" + random_hex_16();
    if (::mkdir(shm_dir.c_str(), 0700) != 0) {
        secure_zero(plain.data(), plain.size());
        throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: mkdir on /dev/shm failed");
    }
    const std::string stage_path = shm_dir + "/ckpt.pth";
    struct ShmGuard {
        std::string dir;
        std::string file;
        ~ShmGuard() {
            wipe_and_unlink(file);
            ::rmdir(dir.c_str());
        }
    } guard{shm_dir, stage_path};

    const mode_t old_umask = ::umask(0077);
    {
        std::ofstream ofs(stage_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            ::umask(old_umask);
            secure_zero(plain.data(), plain.size());
            throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: cannot stage in /dev/shm");
        }
        ofs.write(reinterpret_cast<const char*>(plain.data()), static_cast<std::streamsize>(plain.size()));
        ofs.flush();
        if (!ofs) {
            ::umask(old_umask);
            secure_zero(plain.data(), plain.size());
            throw std::runtime_error("load_checkpoint_maybe_encrypted_zero_disk: write failed in /dev/shm");
        }
    }
    ::umask(old_umask);
    secure_zero(plain.data(), plain.size());
    plain.clear();
    plain.shrink_to_fit();

    load_fn(stage_path);
}

} // namespace duplex
