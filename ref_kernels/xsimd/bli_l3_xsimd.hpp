/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2026, Marco Barbone and the Flatiron Institute

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are
   met:
    - Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    - Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    - Neither the name(s) of the copyright holder(s) nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
   HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

// ISA-generic gemm and gemmtrsm microkernels. xsimd supplies the vector
// type of the compile target, POET the register count and the unrolled loops.

#ifndef BLIS_L3_XSIMD_HPP
#define BLIS_L3_XSIMD_HPP

#include "blis.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>

#include <poet/poet.hpp>
#include <xsimd/xsimd.hpp>

namespace bli_xsimd
{
// Internal linkage: each configuration compiles its own copy with its own
// ISA flags, and the linker must not merge the copies of a family build.
namespace
{

// Register block: MR rows of C by NV vectors of C, and the k-loop unroll.
struct shape
{
	int mr;
	int nv;
	int ku;
};

// xsimd::fma is one instruction on these targets. On the others it is a
// multiply and an add, and the product needs one more register.
constexpr bool fused_fma = XSIMD_WITH_FMA3_SSE || XSIMD_WITH_FMA4 || XSIMD_WITH_AVX512F || XSIMD_WITH_NEON
                        || XSIMD_WITH_SVE || XSIMD_WITH_VSX || XSIMD_WITH_VXE || XSIMD_WITH_RVV;

template <typename T, typename Arch = xsimd::default_arch>
constexpr int lanes = int( xsimd::batch<T, Arch>::size );

// The register file and the ISA traits the block choice depends on.
struct target
{
	int  vregs;
	int  lanes;
	bool fused;   // fma is one instruction
	bool bcast;   // an x86 broadcast feeds the fmas of one row
	bool shuffle; // a broadcast takes an FP port (SSE: load and shuffle)
	bool lane;    // fma by element (NEON)
};

// A k step loads A as MR / L vectors and multiplies by one lane of them
// when the ISA has fma by element and MR is a multiple of the lanes.
constexpr bool by_lane( const target& t, int mr ) { return t.lane && mr % t.lanes == 0; }

constexpr target make_target( poet::register_info r, int lanes, bool fused )
{
	using poet::instruction_set;
	const bool sse = r.isa == instruction_set::sse2 || r.isa == instruction_set::sse4_2;
	const bool x86 = sse || r.isa == instruction_set::avx || r.isa == instruction_set::avx2
	              || r.isa == instruction_set::avx_512;
	return target{ int( r.vector_registers ), lanes, fused, x86, sse, r.isa == instruction_set::arm_neon };
}

// Registers of A in a k step. x86, first step: the broadcast in use and one
// scratch, the next broadcast or the product of an unfused fma. x86, each
// further unrolled step: all MR broadcasts (gcc and clang hoist them). Fma
// by element: MR / L vectors. Else MR values (gcc for aarch64 loads each A
// value into its own register).
constexpr int a_regs( const target& t, int mr, bool first )
{
	return t.bcast ? ( first ? 2 : mr ) : by_lane( t, mr ) ? mr / t.lanes : mr;
}

// Vector registers that KU unrolled k steps hold: the accumulators, then
// NV vectors of B and the A registers of each step, and off x86 the
// product of an unfused fma. Compilers hoist the loads of all KU steps,
// except where kloop makes them wait, and the steps hold the registers of
// one. AVX-512 at KU = 2: the B loads of the second step wait for the
// first; not when NV > MR (gcc 14 then loads all MR broadcasts of a step
// at once: 4x6v spills). AVX2 with NV >= 2: every load of a step waits for
// all fmas of the one before (gcc and clang spill 12x1v at KU = 4); gcc 12
// and 13 still spill one accumulator of 6x2v at KU = 4, so use gcc >= 14.
// gcc 14 to 16 move one accumulator between registers (3 moves per KU = 4
// loop): 2 to 4% of double gemm on Zen 3, where clang is at parity.
constexpr int live_regs( const target& t, int mr, int nv, int ku )
{
	if ( t.bcast && t.fused && ( t.vregs == 32 ? ku == 2 && nv <= mr : nv > 1 ) ) ku = 1;
	return mr * nv + nv + a_regs( t, mr, true ) + ( ku - 1 ) * ( nv + a_regs( t, mr, false ) )
	     + ( t.fused || t.bcast ? 0 : 1 );
}

// FP port ops and load instructions of one k step.
constexpr int fp_ops( const target& t, int mr, int nv ) { return mr * nv * ( t.fused ? 1 : 2 ) + ( t.shuffle ? mr : 0 ); }
constexpr int loads( const target& t, int mr, int nv ) { return nv + a_regs( t, mr, false ); }

// Order of blocks, per fma: fewest FP port ops, then fewest elements of A
// and B read (Low et al., ACM TOMS 43(2), 2016, sec. 4.2.3), then fewest
// load instructions; then fewest registers and smaller MR. Equal ratios
// give equal quotients: division rounds correctly.
constexpr auto cost( const target& t, int mr, int nv )
{
	const double fma = mr * nv, nr = nv * t.lanes;
	return std::make_tuple( fp_ops( t, mr, nv ) / fma, ( mr + nr ) / ( mr * nr ), loads( t, mr, nv ) / fma,
	                        live_regs( t, mr, nv, 1 ), mr );
}

// The best block whose k step fits the register file and has no more
// loads than fmas, then the largest unroll whose steps still fit. MR is
// even: trmm aborts when MR and NR are both odd, and 1m halves NR.
constexpr shape pick_shape( const target& t )
{
	shape best{ 2, 1, 1 };
	for ( int nv = 1; nv <= t.vregs; ++nv )
		for ( int mr = 2; live_regs( t, mr, nv, 1 ) <= t.vregs; mr += 2 )
			if ( loads( t, mr, nv ) <= mr * nv && cost( t, mr, nv ) < cost( t, best.mr, best.nv ) )
				best = shape{ mr, nv, 1 };
	while ( best.ku < 4 && live_regs( t, best.mr, best.nv, 2 * best.ku ) <= t.vregs )
		best.ku *= 2;
	return best;
}

constexpr bool is( shape s, int mr, int nv, int ku ) { return s.mr == mr && s.nv == nv && s.ku == ku; }
constexpr target target_of( poet::instruction_set isa, int lanes, bool fused )
{
	return make_target( poet::registers_for( isa ), lanes, fused );
}
// The picks, against the native kernels (vectors along N here, along M
// in the assembly ones).
using poet::instruction_set;
static_assert( is( pick_shape( target_of( instruction_set::sse2, 2, false ) ), 2, 4, 1 ), "SSE2 d" );
static_assert( is( pick_shape( target_of( instruction_set::sse2, 4, false ) ), 2, 4, 1 ), "SSE2 f" );
static_assert( is( pick_shape( target_of( instruction_set::avx2, 4, true ) ), 6, 2, 4 ), "AVX2 d: haswell 6x8" );
static_assert( is( pick_shape( target_of( instruction_set::avx2, 8, true ) ), 6, 2, 4 ), "AVX2 f: haswell 6x16" );
static_assert( is( pick_shape( target_of( instruction_set::avx_512, 8, true ) ), 14, 2, 2 ), "AVX-512 d: skx 16x14" );
static_assert( is( pick_shape( target_of( instruction_set::avx_512, 16, true ) ), 14, 2, 2 ), "AVX-512 f" );
static_assert( is( pick_shape( target_of( instruction_set::arm_neon, 2, true ) ), 6, 4, 1 ), "NEON d: armv8a 8x6" );
static_assert( is( pick_shape( target_of( instruction_set::arm_neon, 4, true ) ), 8, 3, 1 ), "NEON f: armv8a 12x8" );

// The build's target, and its block for type T.
constexpr poet::register_info native_regs = poet::available_registers();
template <typename T>
constexpr target native_target = make_target( native_regs, lanes<T>, fused_fma );
template <typename T>
constexpr shape native_shape = pick_shape( native_target<T> );

// x86 loads the A of a k step as MR broadcasts from memory and B as NV
// vectors. With 32 registers the kernel runs on C^T = B^T A^T instead, as
// the skx assembly kernel: A, streamed from L2, comes as vectors, and B,
// held in L1, as broadcasts (Ice Lake SP, gemm n = 2048, gcc 14 and
// clang 21: 1.01 to 1.08 of native, against 0.93 to 1.01).
template <typename T>
constexpr bool native_transposed = native_target<T>.bcast && native_target<T>.vregs == 32;

// Hint only: compilers without the builtin get no prefetch.
inline void prefetch_for_write( [[maybe_unused]] const void* p )
{
#if defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch( p, 1, 3 );
#endif
}

inline void prefetch_for_read( [[maybe_unused]] const void* p )
{
#if defined(__GNUC__) || defined(__clang__)
	__builtin_prefetch( p, 0, 3 );
#endif
}

// The k steps that the row kernel prefetches A ahead: about 96 cycles at
// MR * NV / 2 cycles per step (two fma ports). Ice Lake (haswell config) gemm
// is flat from 60 to 120 cycles and 3 to 6% slower without the prefetch.
constexpr int prefetch_steps( int mr, int nv ) { return ( 192 + mr * nv - 1 ) / ( mr * nv ); }

// Inlines every call in the kernel, the lambdas too: gcc 13 for aarch64
// otherwise calls them out of line and keeps acc in memory (half speed on
// Neoverse N2). BLI_XSIMD_ALWAYS_INLINE goes on a lambda that flatten
// leaves out of line: the solve rows of gemmtrsm with gcc 12 and 13.
#if defined(__GNUC__) || defined(__clang__)
#define BLI_XSIMD_FLATTEN __attribute__((flatten))
#define BLI_XSIMD_ALWAYS_INLINE __attribute__((always_inline))
#define BLI_XSIMD_NOINLINE __attribute__((noinline))
#else
#define BLI_XSIMD_FLATTEN
#define BLI_XSIMD_ALWAYS_INLINE
#define BLI_XSIMD_NOINLINE
#endif

// The k loop starts a 64-byte line: clang's 125-byte d loop then spans 2
// lines, not 3 (3 to 4 % slower on Redwood Cove).
#if defined(__clang__) && defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::code_align)
#define BLI_XSIMD_KLOOP_ALIGN [[clang::code_align(64)]]
#endif
#endif
#ifndef BLI_XSIMD_KLOOP_ALIGN
#define BLI_XSIMD_KLOOP_ALIGN
#endif

// P := kappa * A for one micropanel with broadcast factor 1: P(i, k) at
// p[i + k * ldp] for i < cdim_max, k < n_max, from A(i, k) at
// a[i * inca + k * lda]; zero where i >= cdim or k >= n. Contiguous columns
// (inca 1): vectors along i, the last one masked. Contiguous rows (lda 1):
// L x L blocks through a register transpose. Ref packs every other case.
template <typename T, typename Arch, packm_cxk_ker_ft Ref>
BLI_XSIMD_FLATTEN void packm
     (
             conj_t  conja,
             pack_t  schema,
             dim_t   cdim,
             dim_t   cdim_max,
             dim_t   cdim_bcast,
             dim_t   n,
             dim_t   n_max,
       const void*   kappa0,
       const void*   a0, inc_t inca, inc_t lda,
             void*   p0,             inc_t ldp,
       const void*   params,
       const cntx_t* cntx
     )
{
	if ( cdim_bcast != 1 || ( inca != 1 && lda != 1 ) )
		return Ref( conja, schema, cdim, cdim_max, cdim_bcast, n, n_max, kappa0, a0, inca, lda, p0, ldp, params, cntx );

	using V = xsimd::batch<T, Arch>;
	using M = xsimd::batch_bool<T, Arch>;
	constexpr int L = int( V::size );
	constexpr xsimd::unaligned_mode u{};
	const T* a = static_cast<const T*>( a0 );
	T* __restrict p = static_cast<T*>( p0 );
	const V kappa( *static_cast<const T*>( kappa0 ) );

	// The first c lanes, 0 < c < L.
	const auto first = []( dim_t c ) { return M::from_mask( ( uint64_t( 1 ) << c ) - 1 ); };
	// Rows i0 .. min( i0 + L, cdim_max ) of column k of P.
	const auto put = [&]( dim_t k, dim_t i0, const V& x )
	{
		if ( cdim_max - i0 >= L ) x.store_unaligned( p + k * ldp + i0 );
		else x.store( p + k * ldp + i0, first( cdim_max - i0 ), u );
	};

	if ( inca == 1 )
		for ( dim_t k = 0; k < n; ++k )
			for ( dim_t i0 = 0; i0 < cdim_max; i0 += L )
			{
				const T* x = a + k * lda + i0;
				put( k, i0, cdim - i0 >= L ? kappa * V::load_unaligned( x )
				          : i0 < cdim  ? kappa * V::load( x, first( cdim - i0 ), u ) : V( T( 0 ) ) );
			}
	else
		for ( dim_t k0 = 0; k0 < n; k0 += L )
		{
			const dim_t kn = std::min( dim_t( L ), n - k0 );
			for ( dim_t i0 = 0; i0 < cdim_max; i0 += L )
			{
				// r[ j ]: row i0 + j, columns k0 .. k0 + kn; after the transpose
				// r[ t ]: column k0 + t, rows i0 .. i0 + L.
				std::array<V, L> r;
				poet::static_for<0, L>( [&]( auto j )
				{
					const T* x = a + ( i0 + j ) * inca + k0;
					r[ j ] = i0 + j >= cdim ? V( T( 0 ) )
					       : kn == L      ? kappa * V::load_unaligned( x ) : kappa * V::load( x, first( kn ), u );
				} );
				xsimd::transpose( r.data(), r.data() + L );
				poet::static_for<0, L>( [&]( auto t ) { if ( t < kn ) put( k0 + t, i0, r[ t ] ); } );
			}
		}
	for ( dim_t k = n; k < n_max; ++k )
		for ( dim_t i0 = 0; i0 < cdim_max; i0 += L ) put( k, i0, V( T( 0 ) ) );
}

// f( i, j ) on each element of the m x n tile of C, in storage order: a
// column-stored C (trsm) written row by row costs a cache line per store.
template <typename F>
XSIMD_INLINE void each_ij( dim_t m, dim_t n, inc_t rs_c, inc_t cs_c, F f )
{
	if ( rs_c < cs_c )
		for ( dim_t j = 0; j < n; ++j )
			for ( dim_t i = 0; i < m; ++i ) f( i, j );
	else
		for ( dim_t i = 0; i < m; ++i )
			for ( dim_t j = 0; j < n; ++j ) f( i, j );
}

#if ( defined( __x86_64__ ) || defined( __i386__ ) ) && ( defined( __GNUC__ ) || defined( __clang__ ) )
#define BLI_XSIMD_X86_ASM 1
// The A and B addresses take a dependency on every accumulator: an empty asm
// per accumulator, no instruction. A fold, not static_for: clang rejects the
// asm operands in a generic lambda (static_for's index detection).
template <typename T, typename V>
XSIMD_INLINE void wait_for( const T*& ap, const T*& bp, const V& x )
{
	asm( "" : "+r"( ap ), "+r"( bp ) : "v"( x.data ) );
}
template <typename T, typename V, std::size_t N, std::size_t... I>
XSIMD_INLINE void wait_for_all( const T*& ap, const T*& bp, const std::array<V, N>& acc, std::index_sequence<I...> )
{
	( wait_for( ap, bp, acc[ I ] ), ... );
}
#else
#define BLI_XSIMD_X86_ASM 0
#endif

// acc = A * B over k steps, one MR x NR tile in registers, NR = NV * lanes.
// A is packed as MR-element columns, B as NR-element rows (BBM = BBN = 1).
// Forced inline: gemm and gemmtrsm both call it, and an out-of-line copy
// returns acc through memory.
// PA > 0: A is prefetched PA k steps ahead.
template <typename T, typename Arch, int MR, int NV, int KU, int PA = 0>
XSIMD_INLINE std::array<xsimd::batch<T, Arch>, MR * NV> kloop( dim_t k, const T* a, const T* b,
                                                               std::array<xsimd::batch<T, Arch>, MR * NV> acc = {} )
{
	using V = xsimd::batch<T, Arch>;
	constexpr int L  = int( V::size );
	constexpr int NR = NV * L;

	// One rank-1 update: C_r += a(:,p) * b(p,:).
	const auto step = [&]( const T* ap, const T* bp )
	{
		if constexpr ( PA > 0 )
		{
			// Integer arithmetic: the address may lie past the end of the panel.
			// Each step moves the address by MR elements, so ceil(MR elem / line)
			// lines per step reach every line of A. One more line per step costs
			// 3 to 5 % on Golden and Redwood Cove (6973P-C, Core Ultra 7 155H).
			constexpr int line  = int( poet::constructive_interference_size() );
			const auto    ahead = reinterpret_cast<std::uintptr_t>( ap ) + PA * MR * sizeof( T );
			poet::static_for<0, ( MR * int( sizeof( T ) ) + line - 1 ) / line>( [&]( auto l )
			{
				prefetch_for_read( reinterpret_cast<const void*>( ahead + l * line ) );
			} );
		}
		std::array<V, NV> bv;
		poet::static_for<0, NV>( [&]( auto j ) { bv[ j ] = V::load_unaligned( bp + j * L ); } );

		// NEON: A as MR / L vectors, and a by-element fma per row.
		std::array<V, ( MR + L - 1 ) / L> av;
		constexpr bool lane = native_target<T>.lane && MR % L == 0;
		if constexpr ( lane )
			poet::static_for<0, MR / L>( [&]( auto v ) { av[ v ] = V::load_unaligned( ap + v * L ); } );
		poet::static_for<0, MR>( [&]( auto i )
		{
			const V ai = lane ? V( av[ i / L ].get( i % L ) ) : V( ap[ i ] );
			poet::static_for<0, NV>( [&]( auto j )
			{
				acc[ i * NV + j ] = xsimd::fma( ai, bv[ j ], acc[ i * NV + j ] );
			} );
		} );
	};

	// Not poet::dynamic_for: its out-of-line tail takes the body by
	// reference, so acc escapes and clang keeps it in memory.
	BLI_XSIMD_KLOOP_ALIGN for ( dim_t q = k / KU; q != 0; --q )
	{
		poet::static_for<0, KU>( [&]( auto u )
		{
			const T* ap = a + u * MR;
			const T* bp = b + u * NR;
			// Loads of step u wait for step u - 1, or compilers load early and
			// spill (see live_regs). KU = 2: B waits for the last fma (with
			// every fma, clang rolls the loop back to one step). KU = 4: A and
			// B wait for every fma.
#if BLI_XSIMD_X86_ASM
			if constexpr ( u > 0 && KU == 2 ) asm( "" : "+r"( bp ) : "v"( acc[ MR * NV - 1 ].data ) );
			if constexpr ( u > 0 && KU > 2 ) wait_for_all( ap, bp, acc, std::make_index_sequence<MR * NV>{} );
#endif
			step( ap, bp );
		} );
		a += KU * MR;
		b += KU * NR;
	}
	for ( dim_t q = k % KU; q != 0; --q )
	{
		step( a, b );
		a += MR;
		b += NR;
	}
	return acc;
}

// C := beta * C + ct for a full tile of column-stored C, ct an MR x NR
// row-stored tile: L x L transposes give the columns of C. Out of line, so
// that its registers do not crowd the k loop (gcc 12 then spills).
template <typename T, typename Arch, int MR, int NV>
BLI_XSIMD_NOINLINE void store_cols( const T* ct, T beta_s, T* c, inc_t cs_c )
{
	using V = xsimd::batch<T, Arch>;
	constexpr int L  = int( V::size );
	constexpr int NR = NV * L;
	constexpr xsimd::unaligned_mode u{};
	const V beta( beta_s );
	poet::static_for<0, ( MR + L - 1 ) / L>( [&]( auto r ) BLI_XSIMD_ALWAYS_INLINE
	{
		constexpr int i0 = r * L, h = MR - i0 < L ? MR - i0 : L;
		const auto    mask = xsimd::batch_bool<T, Arch>::from_mask( ( uint64_t( 1 ) << h ) - 1 );
		poet::static_for<0, NV>( [&]( auto v ) BLI_XSIMD_ALWAYS_INLINE
		{
			std::array<V, L> t;
			poet::static_for<0, L>( [&]( auto i )
			{
				if constexpr ( i < h ) t[ i ] = V::load_aligned( ct + ( i0 + i ) * NR + v * L );
				else t[ i ] = V( T( 0 ) );
			} );
			xsimd::transpose( t.data(), t.data() + L );
			poet::static_for<0, L>( [&]( auto j )
			{
				T* cj = c + ( v * L + j ) * cs_c + i0;
				if constexpr ( h == L )
					( beta_s == T( 0 ) ? t[ j ] : xsimd::fma( beta, V::load_unaligned( cj ), t[ j ] ) ).store_unaligned( cj );
				else
				{
					const V cv = beta_s == T( 0 ) ? t[ j ] : xsimd::fma( beta, V::load( cj, mask, u ), t[ j ] );
					if constexpr ( std::is_base_of_v<xsimd::avx512f, Arch> ) cv.store( cj, mask, u );
					else
					{
						// No masked store without AVX-512: Zen 2 to 4 run vmaskmovpd and
						// vmaskmovps (m256) as 18 and 42 uops, one per 6 and 12 cycles.
						alignas( Arch::alignment() ) T tj[ V::size ];
						cv.store_aligned( tj );
						std::memcpy( cj, tj, h * sizeof( T ) );
					}
				}
			} );
		} );
	} );
}

// C := beta * C + alpha * A * B for one MR x NR tile.
// The kernel prefers row-stored C (cs_c == 1). Every other case, edge
// tiles included, goes through a contiguous temporary tile.
// CP > 0: C is prefetched CP k steps before the end of the k loop, else before it.
// PA > 0: A is prefetched PA k steps ahead.
template <typename T, typename Arch, int MR, int NV, int KU, int CP = 0, int PA = 0>
BLI_XSIMD_FLATTEN void gemm
     (
             dim_t      m,
             dim_t      n,
             dim_t      k,
       const void*      alpha0,
       const void*      a0,
       const void*      b0,
       const void*      beta0,
             void*      c0, inc_t rs_c, inc_t cs_c,
       const auxinfo_t*,
       const cntx_t*
     )
{
	using V = xsimd::batch<T, Arch>;
	constexpr int L  = int( V::size );
	constexpr int NR = NV * L;

	T* c = static_cast<T*>( c0 );

	// The C update follows the k loop. For large problems C comes from L3 or
	// memory: start every line of the m x n tile on its way.
	const auto prefetch_c = [&]
	{
		if ( cs_c != 1 ) return;
		constexpr int line  = int( poet::constructive_interference_size() / sizeof( T ) );
		constexpr int lines = ( NR + line - 1 ) / line + 1; // +1: rows need not start a line
		// gcc 14.2 drops these prefetches: modref sees no side effect in a prefetch and cddce
		// deletes the calls to the out-of-line lambdas (12-18% gemm d). gcc 14.4, 15 and 16 keep them.
		poet::static_for<0, MR>( [&]( auto i )
		{
			if ( i < m )
				poet::static_for<0, lines>( [&]( auto l )
				{
					prefetch_for_write( c + i * rs_c + ( l * line < n ? l * line : n - 1 ) );
				} );
		} );
	};
	const T* a = static_cast<const T*>( a0 );
	const T* b = static_cast<const T*>( b0 );
	std::array<V, MR * NV> acc;
	if constexpr ( CP > 0 )
	{
		const dim_t k0 = k > CP ? k - CP : 0;
		acc = kloop<T, Arch, MR, NV, KU, PA>( k0, a, b );
		prefetch_c();
		acc = kloop<T, Arch, MR, NV, KU, PA>( k - k0, a + k0 * MR, b + k0 * NR, acc );
	}
	else
	{
		prefetch_c();
		acc = kloop<T, Arch, MR, NV, KU, PA>( k, a, b );
	}

	const V alpha( *static_cast<const T*>( alpha0 ) );
	const T beta_s = *static_cast<const T*>( beta0 );
	const V beta( beta_s );

	if ( m == MR && n == NR && cs_c == 1 )
	{
		// beta == 0 must not read C: it may hold NaN or Inf.
		if ( beta_s == T( 0 ) )
			poet::static_for<0, MR>( [&]( auto i )
			{
				poet::static_for<0, NV>( [&]( auto j )
				{
					( alpha * acc[ i * NV + j ] ).store_unaligned( c + i * rs_c + j * L );
				} );
			} );
		else
			poet::static_for<0, MR>( [&]( auto i )
			{
				poet::static_for<0, NV>( [&]( auto j )
				{
					T* cij = c + i * rs_c + j * L;
					xsimd::fma( beta, V::load_unaligned( cij ), alpha * acc[ i * NV + j ] ).store_unaligned( cij );
				} );
			} );
		return;
	}

	alignas( Arch::alignment() ) T ct[ MR * NR ];
	poet::static_for<0, MR>( [&]( auto i )
	{
		poet::static_for<0, NV>( [&]( auto j )
		{
			( alpha * acc[ i * NV + j ] ).store_aligned( ct + i * NR + j * L );
		} );
	} );

	// Column-stored C, full tile: the reference gemmtrsm calls gemm_t so.
	if ( m == MR && n == NR && rs_c == 1 ) return store_cols<T, Arch, MR, NV>( ct, beta_s, c, cs_c );

	each_ij( m, n, rs_c, cs_c, [&]( dim_t i, dim_t j )
	{
		T& cij = c[ i * rs_c + j * cs_c ];
		cij = beta_s == T( 0 ) ? ct[ i * NR + j ] : beta_s * cij + ct[ i * NR + j ];
	} );
}

// gemm on C^T = B^T A^T: a column-preferential kernel with MR = NV * lanes
// rows of A as vectors and NR = MR columns of B as broadcasts. C is
// prefetched 32 k steps before the end: 448 cycles at 14 per step (28 FMA,
// 2 ports) cover 100 ns of memory latency up to 4.5 GHz. Ice Lake SP and
// Genoa gemm, against 16 steps: -0.15 to +1.1%.
template <typename T, typename Arch, int MR, int NV, int KU>
BLI_XSIMD_FLATTEN void gemm_t
     (
             dim_t      m,
             dim_t      n,
             dim_t      k,
       const void*      alpha,
       const void*      a,
       const void*      b,
       const void*      beta,
             void*      c, inc_t rs_c, inc_t cs_c,
       const auxinfo_t* data,
       const cntx_t*    cntx
     )
{
	gemm<T, Arch, MR, NV, KU, 32>( n, m, k, alpha, b, a, beta, c, cs_c, rs_c, data, cntx );
}

// b11 := inv(a11) * ( alpha * b11 - a1x * bx1 ) and C := b11 on the m x n
// tile. a11 is the lower (Lower) or upper triangle, packed as MR-element
// columns. With preinversion, packm stores the inverse of its diagonal.
// The solve runs on the registers of the gemm update. Like the reference
// kernel, it writes all of b11: packm fills the edge padding with zeros.
// The update has KU = 1: at KU = 4 gcc 12 to 16 spill (AVX2 6x2v).
template <typename T, typename Arch, int MR, int NV, bool Lower>
BLI_XSIMD_FLATTEN void gemmtrsm
     (
             dim_t      m,
             dim_t      n,
             dim_t      k,
       const void*      alpha0,
       const void*      a1x0,
       const void*      a110,
       const void*      bx10,
             void*      b110,
             void*      c0, inc_t rs_c, inc_t cs_c,
       const auxinfo_t*,
       const cntx_t*
     )
{
	using V = xsimd::batch<T, Arch>;
	constexpr int L  = int( V::size );
	constexpr int NR = NV * L;

	const T* a11 = static_cast<const T*>( a110 );
	T*       b11 = static_cast<T*>( b110 );
	T*       c   = static_cast<T*>( c0 );

	std::array<V, MR * NV> x = kloop<T, Arch, MR, NV, 1>( k, static_cast<const T*>( a1x0 ), static_cast<const T*>( bx10 ) );

	const V alpha( *static_cast<const T*>( alpha0 ) );
	poet::static_for<0, MR>( [&]( auto i )
	{
		poet::static_for<0, NV>( [&]( auto j )
		{
			x[ i * NV + j ] = xsimd::fms( alpha, V::load_unaligned( b11 + i * NR + j * L ), x[ i * NV + j ] );
		} );
	} );

	// Row i needs the solved rows before it (lower) or after it (upper).
	poet::static_for<0, MR>( [&]( auto s ) BLI_XSIMD_ALWAYS_INLINE
	{
		constexpr int i = Lower ? s : MR - 1 - s;
		poet::static_for<0, MR>( [&]( auto l )
		{
			if constexpr ( Lower ? l < i : l > i )
			{
				const V ail( a11[ i + l * MR ] );
				poet::static_for<0, NV>( [&]( auto j )
				{
					x[ i * NV + j ] = xsimd::fnma( ail, x[ l * NV + j ], x[ i * NV + j ] );
				} );
			}
		} );
		const V aii( a11[ i + i * MR ] );
		poet::static_for<0, NV>( [&]( auto j )
		{
#ifdef BLIS_ENABLE_TRSM_PREINVERSION
			x[ i * NV + j ] *= aii;
#else
			x[ i * NV + j ] /= aii;
#endif
			x[ i * NV + j ].store_unaligned( b11 + i * NR + j * L );
		} );
	} );

	if ( m == MR && n == NR && cs_c == 1 )
	{
		poet::static_for<0, MR>( [&]( auto i )
		{
			poet::static_for<0, NV>( [&]( auto j ) { x[ i * NV + j ].store_unaligned( c + i * rs_c + j * L ); } );
		} );
		return;
	}
	each_ij( m, n, rs_c, cs_c, [&]( dim_t i, dim_t j ) { c[ i * rs_c + j * cs_c ] = b11[ i * NR + j ]; } );
}

} // namespace
} // namespace bli_xsimd

#endif
