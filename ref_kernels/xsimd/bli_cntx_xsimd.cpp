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

// Compiled once per configuration with its kernel flags, so
// xsimd::default_arch is the ISA of that configuration. Replaces the
// reference gemm, gemmtrsm, level-1v and level-1f kernels of the native
// context, and sets register and cache blocksizes from the register file
// and the cache geometry.

#include "bli_l3_xsimd.hpp"
#include "bli_l1_xsimd.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <type_traits>

#ifdef __linux__
#include <unistd.h>
#elif defined( _WIN32 )
#include <vector>
#include <windows.h>
#endif

// The reference kernels of this configuration: the level-1 xsimd kernels
// call them for the cases they do not vectorize.
#define REFNAME( op ) PASTECH( op, BLIS_CNAME_INFIX, BLIS_REF_SUFFIX )
#define REFPROT( op, ID ) ID##_KER_PROT( float, s, REFNAME( op ) ) ID##_KER_PROT( double, d, REFNAME( op ) )
#define REFPROTF( op, ID, FF ) REFPROT( op, ID )
extern "C"
{
BLI_XSIMD_L1V( REFPROT )
BLI_XSIMD_L1F( REFPROTF )
PACKM_KER_PROT2( float, float, s, s, REFNAME( packm ) )
PACKM_KER_PROT2( double, double, d, d, REFNAME( packm ) )
}

namespace bli_xsimd
{
namespace
{

struct cache
{
	long size;
	long ways;
	long line;

	constexpr long sets() const { return size / ( ways * line ); }
};

// Low et al. 2016, sec. 4.3: B_r (kc x nr) stays in L1 while successive
// A_r (mr x kc) panels replace each other. A_r and B_r share `ways` ways of
// every set in proportion mr : nr, not rounded to whole ways as in the
// paper (kc 170 instead of 256 for float 6x16, 2% slower).
// def: W - 1 ways, one stays free for C. max: all W ways; BLIS merges a
// small last k block into the one before, which saves one pass over C.
constexpr long kc_l1( long mr, long nr, long elem, cache l1, long ways )
{
	return ways * l1.sets() * l1.line / ( ( mr + nr ) * elem );
}

// The same argument one level out: A_c (mc x kc) in L2 next to B_r, and
// B_c (kc x nc) in L3 next to A_c. The result is a multiple of step.
constexpr long block_outer( long kc, long other, long elem, cache lx, long step )
{
	const long per_way = lx.sets() * lx.line;
	const long other_ways = ( other * kc * elem + per_way - 1 ) / per_way;
	long ways = lx.ways - 1 - other_ways;
	if ( ways < 1 ) ways = 1;
	const long x = ways * per_way / ( kc * elem );
	return x < step ? step : x / step * step;
}

// The transposed AVX-512 kernel streams A_r and B_r from L2 (d: 240 B per
// 14 cycles, against 64 B per cycle), so L1 does not bound KC. The fixed cost
// of the C update in each call does: KC grows until A_c (mc x kc), B_r and
// the next B_r fill 4/5 of L2. Ice Lake SP gemm drops 1.6 to 12% from 0.85 of
// L2 up; on it and on Genoa this KC is 0 to 0.5% below the best KC x MC cell.
constexpr long kc_l2( long mc, long nr, long elem, cache l2 )
{
	return 4 * l2.size / 5 / ( ( mc + 2 * nr ) * elem );
}

// Reference values: config/haswell (KC = 256 for d 6x8 on a 32 KiB 8-way
// L1) and the AMD Kaveri example of Low et al. 2016 sec. 5.3.2 (mc = 1788
// for 4x6, kc = 128 on a 2 MiB 16-way L2).
static_assert( kc_l1( 6, 8, 8, cache{ 32768, 8, 64 }, 7 ) == 256, "haswell kc" );
static_assert( kc_l1( 6, 8, 8, cache{ 32768, 8, 64 }, 8 ) == 292, "haswell kc max" );
static_assert( block_outer( 128, 6, 8, cache{ 2097152, 16, 64 }, std::lcm( 4L, 6L ) ) == 1788, "kaveri mc" );
// Ice Lake SP (1.25 MiB L2), d 16x14 at MC 224; Genoa (1 MiB L2), f 32x14 at MC 224.
static_assert( kc_l2( 224, 14, 8, cache{ 1310720, 20, 64 } ) == 520, "ice lake d kc" );
static_assert( kc_l2( 224, 14, 4, cache{ 1048576, 8, 64 } ) == 832, "genoa f kc" );

struct caches
{
	cache level[ 3 ]; // L1 data, L2, L3; size 0: not known
};

// Number of CPUs in a sysfs list such as "0-3,8".
constexpr long count_cpus( const char* s )
{
	long n = 0;
	while ( *s >= '0' && *s <= '9' )
	{
		long a = 0;
		while ( *s >= '0' && *s <= '9' ) a = 10 * a + ( *s++ - '0' );
		long b = a;
		if ( *s == '-' )
		{
			b = 0;
			for ( ++s; *s >= '0' && *s <= '9'; ++s ) b = 10 * b + ( *s - '0' );
		}
		n += b - a + 1;
		if ( *s == ',' ) ++s;
	}
	return n;
}
static_assert( count_cpus( "3-4\n" ) == 2 && count_cpus( "12-15" ) == 4, "cpu list" );
static_assert( count_cpus( "0,2,4-7,10\n" ) == 7 && count_cpus( "5" ) == 1, "cpu list" );

#if defined( __linux__ ) || defined( _WIN32 )
// One cache of a CPU, `sharing` CPUs on it. Per level the smallest data or
// unified cache wins: the blocksizes then fit every core type of a hybrid
// CPU and do not depend on the CPU that runs bli_init(). Each thread packs
// its own A_c, so L2 is divided by the CPUs that share it. L1 and L3 are
// not: an SMT sibling rarely shares the core, and the threads share B_c.
void keep( caches& c, long lvl, long sharing, cache x )
{
	if ( lvl == 2 && sharing > 1 ) x.size /= sharing;
	if ( lvl < 1 || lvl > 3 || x.ways <= 0 || x.line <= 0 || x.sets() <= 0 ) return;
	cache& best = c.level[ lvl - 1 ];
	if ( best.size == 0 || x.size < best.size ) best = x;
}
#endif

#ifdef __linux__
// The first line of a file, without the newline; empty if it is missing.
std::string read_line( const std::string& path )
{
	std::ifstream f( path );
	std::string line;
	std::getline( f, line );
	return line;
}

// A sysfs number such as "48K"; 0 if the file is missing.
long read_size( const std::string& path )
{
	const std::string s = read_line( path );
	char* end = nullptr;
	const long v = std::strtol( s.c_str(), &end, 10 );
	return *end == 'K' ? v << 10 : *end == 'M' ? v << 20 : v;
}

// Linux sysfs, every cache of every CPU.
caches query_caches()
{
	caches c{};
	const long ncpu = sysconf( _SC_NPROCESSORS_CONF );
	for ( long cpu = 0; cpu < ncpu; ++cpu )
		for ( int i = 0; ; ++i )
		{
			const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string( cpu ) + "/cache/index"
			                      + std::to_string( i ) + "/";
			const std::string type = read_line( dir + "type" );
			if ( type.empty() ) break;
			if ( type == "Instruction" ) continue;
			keep( c, read_size( dir + "level" ), count_cpus( read_line( dir + "shared_cpu_list" ).c_str() ),
			      cache{ read_size( dir + "size" ), read_size( dir + "ways_of_associativity" ),
			             read_size( dir + "coherency_line_size" ) } );
		}
	return c;
}
#elif defined( _WIN32 )
// Windows: every cache that GetLogicalProcessorInformationEx reports; the
// sharing CPUs are the bits of its processor group mask.
caches query_caches()
{
	caches c{};
	DWORD len = 0;
	GetLogicalProcessorInformationEx( RelationCache, nullptr, &len );
	std::vector<char> buf( len );
	if ( len == 0
	     || !GetLogicalProcessorInformationEx( RelationCache,
	                                           reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>( buf.data() ), &len ) )
		return c;
	for ( DWORD off = 0; off < len; )
	{
		const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>( buf.data() + off );
		off += e->Size;
		const CACHE_RELATIONSHIP& r = e->Cache;
		if ( e->Relationship != RelationCache || r.Type == CacheInstruction || r.Associativity == CACHE_FULLY_ASSOCIATIVE )
			continue;
		long sharing = 0;
		for ( KAFFINITY m = r.GroupMask.Mask; m != 0; m &= m - 1 ) ++sharing;
		keep( c, r.Level, sharing, cache{ long( r.CacheSize ), long( r.Associativity ), long( r.LineSize ) } );
	}
	return c;
}
#else
caches query_caches() { return {}; }
#endif

// Sets the xsimd gemm, gemmtrsm and packm kernels for type T and their
// blocksizes, and the reference trsm kernels: they read MR and NR from the
// context, native ones may assume the native register block. A cache level
// without geometry keeps the value of the configuration, rounded to the new
// register block.
template <typename T>
void use_xsimd_l3( num_t dt, const caches& c, const cntx_t* ref, cntx_t* cntx )
{
	for ( ukr_t u : { BLIS_TRSM_L_UKR, BLIS_TRSM_U_UKR } )
		bli_cntx_set_ukr_dt( bli_cntx_get_ukr_dt( dt, u, ref ), dt, u, cntx );
	using A = xsimd::default_arch;
	constexpr int MR = native_shape<T>.mr, NV = native_shape<T>.nv, KU = native_shape<T>.ku;
	// The packm of the configuration (assembly on haswell and zen3, the
	// reference C one elsewhere) has vector paths for the panel widths MR and
	// NR of the reference context, and beats the xsimd one there (zen3, float,
	// gemm n = 512: 0.986 vs 0.915 of native). It stays when both widths hit
	// them, and without AVX-512: SSE2 emulates the masked loads and stores
	// (clang, generic, float, n = 512: 0.82 vs 1.22). The assembly one also
	// beats the reference C one (zen3 on Genoa, clang, float gemm: 0.998 to
	// 1.006 of native, against 0.972 to 0.983).
	constexpr packm_cxk_ker_ft ref_packm
		= std::is_same_v<T, float> ? &PASTEMAC( s, s, REFNAME( packm ) ) : &PASTEMAC( d, d, REFNAME( packm ) );
	const auto own_packm = reinterpret_cast<packm_cxk_ker_ft>( bli_cntx_get_ukr_dt( dt, BLIS_PACKM_KER, cntx ) );
	const auto ref_fast  = [&]( dim_t w )
	{ return w == bli_cntx_get_blksz_def_dt( dt, BLIS_MR, ref ) || w == bli_cntx_get_blksz_def_dt( dt, BLIS_NR, ref ); };
	const bool             xs = XSIMD_WITH_AVX512F && !( ref_fast( MR ) && ref_fast( NV * lanes<T> ) );
	const packm_cxk_ker_ft pk = xs ? &packm<T, A, ref_packm> : own_packm;
	bli_cntx_set_ukr_dt( reinterpret_cast<void_fp>( pk ), dt, BLIS_PACKM_KER, cntx );
	// The transposed kernel takes the reference gemmtrsm, as the skx
	// assembly one: its triangle would lie along the vectors.
	constexpr bool TR = native_transposed<T>;
	bli_cntx_set_ukr_dt( TR ? reinterpret_cast<void_fp>( &gemm_t<T, A, MR, NV, KU> )
	                        : reinterpret_cast<void_fp>( &gemm<T, A, MR, NV, KU, 0, prefetch_steps( MR, NV )> ), dt, BLIS_GEMM_UKR, cntx );
	bli_cntx_set_ukr_pref_dt( !TR, dt, BLIS_GEMM_UKR_ROW_PREF, cntx );
	bli_cntx_set_ukr_dt( TR ? bli_cntx_get_ukr_dt( dt, BLIS_GEMMTRSM_L_UKR, ref )
	                        : reinterpret_cast<void_fp>( &gemmtrsm<T, A, MR, NV, KU, true> ), dt, BLIS_GEMMTRSM_L_UKR, cntx );
	bli_cntx_set_ukr_dt( TR ? bli_cntx_get_ukr_dt( dt, BLIS_GEMMTRSM_U_UKR, ref )
	                        : reinterpret_cast<void_fp>( &gemmtrsm<T, A, MR, NV, KU, false> ), dt, BLIS_GEMMTRSM_U_UKR, cntx );
	for ( ukr_pref_t u : { BLIS_GEMMTRSM_L_UKR_ROW_PREF, BLIS_GEMMTRSM_U_UKR_ROW_PREF } )
		bli_cntx_set_ukr_pref_dt( TR ? bli_cntx_get_ukr_prefs_dt( dt, u, ref ) : true, dt, u, cntx );

	const long mr   = TR ? NV * lanes<T> : MR;
	const long nr   = TR ? MR : NV * lanes<T>;
	const long elem = sizeof( T );
	const long step = std::lcm( mr, nr );
	const auto config = [&]( bszid_t id, long mult )
	{
		const long v = bli_cntx_get_blksz_def_dt( dt, id, cntx );
		return v < mult ? mult : v / mult * mult;
	};
	const cache& l1 = c.level[ 0 ];
	const cache& l2 = c.level[ 1 ];
	const cache& l3 = c.level[ 2 ];
	// Streamed panels: KC as large as L2 holds, no larger max. B_r comes from
	// L3 once per MC rows: elem / (2 MC) bytes per flop. MC >= 28 elem holds it
	// to 1/56; d at MC 112 (1/28) loses 2 to 3 % on Emerald and Granite Rapids.
	// Each call pays a fixed C update, so KC stays at least the configuration's.
	const bool stream = TR && l2.size;
	const long mc_s   = ( 28 * elem + step - 1 ) / step * step;
	const long kc     = stream ? std::max( kc_l2( mc_s, nr, elem, l2 ), config( BLIS_KC, 1 ) )
	                  : l1.size ? kc_l1( mr, nr, elem, l1, std::max( l1.ways - 1, 1L ) ) : config( BLIS_KC, 1 );
	const long kc_max = stream || !l1.size ? kc : kc_l1( mr, nr, elem, l1, l1.ways );
	const long mc     = stream ? mc_s : l2.size ? block_outer( kc, nr, elem, l2, step ) : config( BLIS_MC, step );
	const long nc     = l3.size ? block_outer( kc, mc, elem, l3, step ) : config( BLIS_NC, step );

	// Changes the entry of type T only.
	const auto set = [&]( bszid_t id, bszid_t mult, dim_t def, dim_t max )
	{
		blksz_t b = *bli_cntx_get_blksz( id, cntx );
		bli_blksz_set_def( def, dt, &b );
		bli_blksz_set_max( max, dt, &b );
		bli_cntx_set_blksz( id, &b, mult, cntx );
	};
	set( BLIS_MR,  BLIS_MR,  mr, mr );
	set( BLIS_NR,  BLIS_NR,  nr, nr );
	set( BLIS_MC,  BLIS_MR,  mc, mc );
	set( BLIS_KC,  BLIS_KR,  kc, kc_max );
	set( BLIS_NC,  BLIS_NR,  nc, nc );
	set( BLIS_BBM, BLIS_BBM, 1,  1 );
	set( BLIS_BBN, BLIS_BBN, 1,  1 );
}

// Sets the xsimd level-1v and level-1f kernels of type T where replace
// is true.
template <typename T, typename R>
void use_xsimd_l1( num_t dt, R replace, cntx_t* cntx )
{
	using A = xsimd::default_arch;
	const auto use = [&]( ukr_t id, auto k )
	{
		if ( replace( dt, id ) ) bli_cntx_set_ukr_dt( reinterpret_cast<void_fp>( k ), dt, id, cntx );
	};
	constexpr bool f = std::is_same_v<T, float>;
#define REF( op ) ( f ? &PASTEMAC( s, REFNAME( op ) ) : &PASTEMAC( d, REFNAME( op ) ) )
#define USE( op, ID ) use( BLIS_##ID##_KER, &op<T, A, REF( op )> );
#define USEF( op, ID, FF ) use( BLIS_##ID##_KER, &op<T, A, REF( op ), FF> );
	BLI_XSIMD_L1V( USE )
	BLI_XSIMD_L1F( USEF )
#undef USEF
#undef USE
#undef REF
}

} // namespace
} // namespace bli_xsimd

// Uses the xsimd gemm kernels for each real type whose gemm kernel is the
// reference C one, and each xsimd level-1 kernel where the native one is
// the reference one; force replaces all (tests, benchmarks). Native kernels
// stay: xsimd is their fallback. gemmtrsm follows gemm, because both must
// use the same MR and NR.
extern "C" void PASTEMAC(cntx_init_,BLIS_CNAME,_xsimd)( cntx_t* cntx, bool force ) noexcept
{
	using namespace bli_xsimd;

	cntx_t ref;
	PASTEMAC(cntx_init_,BLIS_CNAME,_ref)( &ref );
	const auto replace = [&]( num_t dt, ukr_t id )
	{
		return force || bli_cntx_get_ukr_dt( dt, id, cntx ) == bli_cntx_get_ukr_dt( dt, id, &ref );
	};
	const bool s = replace( BLIS_FLOAT, BLIS_GEMM_UKR );
	const bool d = replace( BLIS_DOUBLE, BLIS_GEMM_UKR );
	if ( s || d )
	{
		const caches c = query_caches();
		if ( s ) use_xsimd_l3<float>( BLIS_FLOAT, c, &ref, cntx );
		if ( d ) use_xsimd_l3<double>( BLIS_DOUBLE, c, &ref, cntx );
	}
	use_xsimd_l1<float>( BLIS_FLOAT, replace, cntx );
	use_xsimd_l1<double>( BLIS_DOUBLE, replace, cntx );
	bli_cntx_free( &ref );
}
