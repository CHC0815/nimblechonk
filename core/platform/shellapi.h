#pragma once
#include "windows.h"

LPWSTR* CommandLineToArgvW(LPCWSTR cmdline, int* num_args);
