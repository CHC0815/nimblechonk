#pragma once
#include "windows.h"

using NTSTATUS = int32_t;
using BCRYPT_ALG_HANDLE = void*;
using BCRYPT_HASH_HANDLE = void*;
#define BCRYPT_SHA256_ALGORITHM L"SHA256"
#define NT_SUCCESS(Status) (((NTSTATUS)(Status)) >= 0)

NTSTATUS BCryptOpenAlgorithmProvider(BCRYPT_ALG_HANDLE* out, LPCWSTR alg, LPCWSTR impl, ULONG flags);
NTSTATUS BCryptCloseAlgorithmProvider(BCRYPT_ALG_HANDLE h, ULONG flags);
NTSTATUS BCryptCreateHash(BCRYPT_ALG_HANDLE alg, BCRYPT_HASH_HANDLE* out, BYTE* obj, ULONG obj_len, BYTE* secret, ULONG secret_len, ULONG flags);
NTSTATUS BCryptHashData(BCRYPT_HASH_HANDLE h, BYTE* input, ULONG len, ULONG flags);
NTSTATUS BCryptFinishHash(BCRYPT_HASH_HANDLE h, BYTE* out, ULONG len, ULONG flags);
NTSTATUS BCryptDestroyHash(BCRYPT_HASH_HANDLE h);
