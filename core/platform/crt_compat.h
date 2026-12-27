#pragma once
#include <cstdio>
#include <cstdint>
#include <cwchar>

FILE* _wfopen(const wchar_t* path, const wchar_t* mode);
inline int _fseeki64(FILE* f, int64_t off, int origin) { return fseeko(f, (off_t)off, origin); }
inline int64_t _ftelli64(FILE* f) { return (int64_t)ftello(f); }
int _wcsicmp(const wchar_t* a, const wchar_t* b);
int _putenv_s(const char* name, const char* val);
