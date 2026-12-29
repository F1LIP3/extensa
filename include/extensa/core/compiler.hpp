#pragma once

#if defined(_MSC_VER)
#define EXTENSA_RESTRICT __restrict
#define EXTENSA_FORCEINLINE __forceinline
#define EXTENSA_NOINLINE __declspec(noinline)
#else
#define EXTENSA_RESTRICT __restrict__
#define EXTENSA_FORCEINLINE __attribute__((always_inline)) inline
#define EXTENSA_NOINLINE __attribute__((noinline))
#endif
