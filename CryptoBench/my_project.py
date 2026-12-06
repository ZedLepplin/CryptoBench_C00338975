import argparse
import csv
import os
from pathlib import Path
from time import perf_counter_ns

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, mlkem, padding, rsa, x25519
from cryptography.hazmat.primitives.asymmetric import mldsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, AESGCMSIV, ChaCha20Poly1305

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in range(101):
        start = perf_counter_ns()
        private_key = x25519.X25519PrivateKey.generate()
        end = perf_counter_ns()

        rows.append(("kem", "X25519", "keygen", 0, run, end - start))
        del private_key

    receiver_private = x25519.X25519PrivateKey.generate()
    receiver_public = receiver_private.public_key()

    def encapsulate():
        ephemeral_private = x25519.X25519PrivateKey.generate()
        shared_secret = ephemeral_private.exchange(receiver_public)
        ciphertext = ephemeral_private.public_key().public_bytes_raw()
        return shared_secret, ciphertext

    def decapsulate(ciphertext):
        ephemeral_public = x25519.X25519PublicKey.from_public_bytes(ciphertext)
        return receiver_private.exchange(ephemeral_public)

    expected_secret, fixed_ciphertext = encapsulate()
    if decapsulate(fixed_ciphertext) != expected_secret:
        raise RuntimeError("X25519 shared secrets did not match")

    for run in range(101):
        start = perf_counter_ns()
        result = encapsulate()
        end = perf_counter_ns()
        rows.append(("kem", "X25519", "encapsulate", 0, run, end - start))
        del result

    for run in range(101):
        start = perf_counter_ns()
        result = decapsulate(fixed_ciphertext)
        end = perf_counter_ns()
        rows.append(("kem", "X25519", "decapsulate", 0, run, end - start))
        del result

    def benchmark_ecdh(algorithm, curve):
        receiver_private = ec.generate_private_key(curve)
        receiver_public = receiver_private.public_key()

        def keygen():
            return ec.generate_private_key(curve)

        def encapsulate():
            ephemeral_private = ec.generate_private_key(curve)
            shared_secret = ephemeral_private.exchange(ec.ECDH(), receiver_public)
            ciphertext = ephemeral_private.public_key().public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.UncompressedPoint,
            )
            return shared_secret, ciphertext

        def decapsulate(ciphertext):
            ephemeral_public = ec.EllipticCurvePublicKey.from_encoded_point(
                curve, ciphertext
            )
            return receiver_private.exchange(ec.ECDH(), ephemeral_public)

        expected_secret, fixed_ciphertext = encapsulate()
        if decapsulate(fixed_ciphertext) != expected_secret:
            raise RuntimeError(f"{algorithm} shared secrets did not match")

        def decapsulate_fixed():
            return decapsulate(fixed_ciphertext)

        for operation, perform in (
            ("keygen", keygen),
            ("encapsulate", encapsulate),
            ("decapsulate", decapsulate_fixed),
        ):
            for run in range(101):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()

                rows.append(("kem", algorithm, operation, 0, run, end - start))
                del result

    for algorithm, curve in (
        ("ECDH-P-256", ec.SECP256R1()),
        ("ECDH-P-384", ec.SECP384R1()),
        ("ECDH-P-521", ec.SECP521R1()),
    ):
        benchmark_ecdh(algorithm, curve)

    def benchmark_rsa_oaep(algorithm, key_size):
        def keygen():
            return rsa.generate_private_key(
                public_exponent=65537,
                key_size=key_size,
            )

        receiver_private = keygen()
        receiver_public = receiver_private.public_key()
        oaep = padding.OAEP(
            mgf=padding.MGF1(hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        )

        def encapsulate():
            shared_secret = os.urandom(32)
            ciphertext = receiver_public.encrypt(shared_secret, oaep)
            return shared_secret, ciphertext

        expected_secret, fixed_ciphertext = encapsulate()

        def decapsulate():
            return receiver_private.decrypt(fixed_ciphertext, oaep)

        if decapsulate() != expected_secret:
            raise RuntimeError(f"{algorithm} shared secrets did not match")

        for operation, perform, run_count in (
            ("keygen", keygen, 21),
            ("encapsulate", encapsulate, 101),
            ("decapsulate", decapsulate, 101),
        ):
            for run in range(run_count):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()

                rows.append(("kem", algorithm, operation, 0, run, end - start))
                del result

    benchmark_rsa_oaep("RSA-OAEP-3072", 3072)
    benchmark_rsa_oaep("RSA-OAEP-7680", 7680)
        
    def benchmark_mlkem(algorithm, key_type):
        keygen = key_type.generate
        receiver_private = keygen()
        receiver_public = receiver_private.public_key()

        expected_secret, fixed_ciphertext = receiver_public.encapsulate()

        def decapsulate():
            return receiver_private.decapsulate(fixed_ciphertext)

        if decapsulate() != expected_secret:
            raise RuntimeError(f"{algorithm} shared secrets did not match")

        for operation, perform in (
            ("keygen", keygen),
            ("encapsulate", receiver_public.encapsulate),
            ("decapsulate", decapsulate),
        ):
            for run in range(101):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()

                rows.append(("kem", algorithm, operation, 0, run, end - start))
                del result

    benchmark_mlkem("ML-KEM-768", mlkem.MLKEM768PrivateKey)
    benchmark_mlkem("ML-KEM-1024", mlkem.MLKEM1024PrivateKey)

    message = os.urandom(1024)
    signing_key = ed25519.Ed25519PrivateKey.generate()
    verification_key = signing_key.public_key()
    fixed_signature = signing_key.sign(message)

    def sign():
        return signing_key.sign(message)

    def verify():
        verification_key.verify(fixed_signature, message)

    for operation, perform in (
        ("keygen", ed25519.Ed25519PrivateKey.generate),
        ("sign", sign),
        ("verify", verify),
    ):
        for run in range(101):
            start = perf_counter_ns()
            result = perform()
            end = perf_counter_ns()

            rows.append(("signature", "Ed25519", operation, 0, run, end - start))
            del result



    def benchmark_ecdsa(algorithm, curve, hash_algorithm):
        signature_algorithm = ec.ECDSA(hash_algorithm)

        def keygen():
            return ec.generate_private_key(curve)

        private_key = keygen()
        public_key = private_key.public_key()
        fixed_signature = private_key.sign(message, signature_algorithm)

        def sign():
            return private_key.sign(message, signature_algorithm)

        def verify():
            public_key.verify(fixed_signature, message, signature_algorithm)

        for operation, perform in (
            ("keygen", keygen),
            ("sign", sign),
            ("verify", verify),
        ):
            for run in range(101):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()

                rows.append(("signature", algorithm, operation, 0, run, end - start))
                del result

    benchmark_ecdsa("ECDSA-P-256", ec.SECP256R1(), hashes.SHA256())
    benchmark_ecdsa("ECDSA-P-384", ec.SECP384R1(), hashes.SHA384())
    benchmark_ecdsa("ECDSA-P-521", ec.SECP521R1(), hashes.SHA512())    



    def benchmark_rsa_pss(algorithm, key_size):
        def keygen():
            return rsa.generate_private_key(
                public_exponent=65537,
                key_size=key_size,
            )

        hash_algorithm = hashes.SHA256()
        pss = padding.PSS(
            mgf=padding.MGF1(hash_algorithm),
            salt_length=hash_algorithm.digest_size,
        )

        private_key = keygen()
        public_key = private_key.public_key()
        fixed_signature = private_key.sign(message, pss, hash_algorithm)

        def sign():
            return private_key.sign(message, pss, hash_algorithm)

        def verify():
            public_key.verify(fixed_signature, message, pss, hash_algorithm)

        for operation, perform, run_count in (
            ("keygen", keygen, 21),
            ("sign", sign, 101),
            ("verify", verify, 101),
        ):
            for run in range(run_count):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()
                rows.append(("signature", algorithm, operation, 0, run, end - start))
                del result

    benchmark_rsa_pss("RSA-PSS-3072", 3072)
    benchmark_rsa_pss("RSA-PSS-7680", 7680)



    def benchmark_mldsa(algorithm, key_type):
        keygen = key_type.generate
        private_key = keygen()
        public_key = private_key.public_key()
        fixed_signature = private_key.sign(message)

        def sign():
            return private_key.sign(message)

        def verify():
            public_key.verify(fixed_signature, message)

        for operation, perform in (
            ("keygen", keygen),
            ("sign", sign),
            ("verify", verify),
        ):
            for run in range(101):
                start = perf_counter_ns()
                result = perform()
                end = perf_counter_ns()

                rows.append(("signature", algorithm, operation, 0, run, end - start))
                del result

    benchmark_mldsa("ML-DSA-44", mldsa.MLDSA44PrivateKey)
    benchmark_mldsa("ML-DSA-65", mldsa.MLDSA65PrivateKey)
    benchmark_mldsa("ML-DSA-87", mldsa.MLDSA87PrivateKey)


    

    def benchmark_aead(algorithm, cipher_type, key_bytes, message_bytes):
        cipher = cipher_type(os.urandom(key_bytes))
        plaintext = os.urandom(message_bytes)

        fixed_nonce = os.urandom(12)
        fixed_ciphertext = cipher.encrypt(fixed_nonce, plaintext, None)

        if cipher.decrypt(fixed_nonce, fixed_ciphertext, None) != plaintext:
            raise RuntimeError(f"{algorithm} decryption did not match the plaintext")

        for run in range(101):
            nonce = os.urandom(12)
            start = perf_counter_ns()
            ciphertext = cipher.encrypt(nonce, plaintext, None)
            end = perf_counter_ns()

            rows.append(("aead", algorithm, "encrypt", message_bytes, run, end - start))
            del ciphertext

        for run in range(101):
            start = perf_counter_ns()
            recovered = cipher.decrypt(fixed_nonce, fixed_ciphertext, None)
            end = perf_counter_ns()

            rows.append(("aead", algorithm, "decrypt", message_bytes, run, end - start))
            del recovered

    for algorithm, cipher_type, key_bytes in (
        ("AES-128-GCM", AESGCM, 16),
        ("AES-256-GCM", AESGCM, 32),
        ("ChaCha20-Poly1305", ChaCha20Poly1305, 32),
        ("AES-256-GCM-SIV", AESGCMSIV, 32),
    ):
        for message_bytes in (64, 1024, 16384, 1048576):
            benchmark_aead(algorithm, cipher_type, key_bytes, message_bytes)




    output_path = args.output_dir / "raw.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["part", "algorithm", "operation", "message_bytes", "run", "nanoseconds"]
        )
        writer.writerows(rows)

    print(f"Wrote {len(rows)} timing rows to {output_path}")


if __name__ == "__main__":
    main()