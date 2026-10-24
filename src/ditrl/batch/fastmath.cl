#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

/* Bit-exact float32 tanh, exp and log for OpenCL: the same operations in the same order as tanh32,
   exp32 and log32 in fastmath.py, which repeat the FMA code path of ucrtbase's tanhf, expf and logf
   (see the docstring there for the method). They return the same bits as the library only if no
   operation is contracted or relaxed: FP_CONTRACT stays off, the program is built with
   -cl-fp32-correctly-rounded-divide-sqrt, and never with -cl-fast-relaxed-math or
   -cl-denorms-are-zero. exp32 needs double precision. */

/* tanhf constants, by bit pattern as stored in ucrtbase. */
#define TANH_NINE_TENTHS as_float(0x3F666666u)
/* |x| < 0.9: x + x^3 (x^2 (x^2 P0 - P1) - P2) / (x^2 Q0 + Q1) */
#define TANH_P0 as_float(0x384D2B7Du)
#define TANH_P1 as_float(0x3ABFBC9Eu)
#define TANH_P2 as_float(0x3E9058E0u)
#define TANH_Q0 as_float(0x3EAF769Cu)
#define TANH_Q1 as_float(0x3F588550u)
/* 0.9 <= |x| <= 1: the same form with R and S */
#define TANH_R0 as_float(0x382089D8u)
#define TANH_R1 as_float(0x3AA18E00u)
#define TANH_R2 as_float(0x3E7679B1u)
#define TANH_S0 as_float(0x3E95C65Fu)
#define TANH_S1 as_float(0x3F38DB60u)
/* exp(2|x|) for 1 < |x| <= 10: 32/ln2, ln2/32 in a high and a low part, 1/6 */
#define TANH_INV_LN2_32 as_float(0x4238AA3Bu)
#define TANH_LN2_32_HI as_float(0x3CB17000u)
#define TANH_LN2_32_LO as_float(0x3585FDF4u)
#define TANH_SIXTH as_float(0x3E2AAAABu)

/* 2^(j/32) in a high and a low part */
__constant uint TANH_EXP2_HI[32] = {
    0x3F800000u, 0x3F82C000u, 0x3F858000u, 0x3F888000u, 0x3F8B8000u, 0x3F8E8000u, 0x3F91C000u, 0x3F94C000u,
    0x3F980000u, 0x3F9B8000u, 0x3F9EC000u, 0x3FA24000u, 0x3FA5C000u, 0x3FA98000u, 0x3FAD4000u, 0x3FB10000u,
    0x3FB50000u, 0x3FB8C000u, 0x3FBD0000u, 0x3FC10000u, 0x3FC54000u, 0x3FC98000u, 0x3FCE0000u, 0x3FD28000u,
    0x3FD74000u, 0x3FDBC000u, 0x3FE0C000u, 0x3FE58000u, 0x3FEAC000u, 0x3FEFC000u, 0x3FF50000u, 0x3FFA8000u,
};
__constant uint TANH_EXP2_LO[32] = {
    0x00000000u, 0x39D86988u, 0x3AAB0D9Fu, 0x3A407404u, 0x3A2E0F1Eu, 0x3A90E62Du, 0x38F4DCE0u, 0x3AD3BEA3u,
    0x3ADFC146u, 0x39D39B9Cu, 0x3AD4C982u, 0x3AC10C0Cu, 0x3AFB5AA6u, 0x3A856AD3u, 0x3A41F752u, 0x3A8FD607u,
    0x391E6678u, 0x3AEEBD1Du, 0x398A39F4u, 0x3AB13329u, 0x3A9CA845u, 0x3AE6F619u, 0x3A923054u, 0x3AA07647u,
    0x391F9958u, 0x3AEEDE5Fu, 0x39CDEEC0u, 0x3AE41B9Du, 0x37C6E7C0u, 0x3A92E66Fu, 0x3A95F454u, 0x38ECB6D0u,
};

/* np.tanh of a float32, bit for bit as ucrtbase's tanhf computes it. */
float tanh32(float x)
{
    uint bits = as_uint(x);
    uint abits = bits & 0x7FFFFFFFu;
    float a = as_float(abits);
    float s = bits == abits ? 1.0f : -1.0f;
    float a2 = a * a;
    float a3 = a2 * a;

    /* |x| <= 1: rational function, coefficients chosen by |x| < 0.9 */
    int low = a < TANH_NINE_TENTHS;
    float c0 = low ? TANH_P0 : TANH_R0;
    float c1 = low ? TANH_P1 : TANH_R1;
    float c2 = low ? TANH_P2 : TANH_R2;
    float d0 = low ? TANH_Q0 : TANH_S0;
    float d1 = low ? TANH_Q1 : TANH_S1;
    float num = fma(a2, fma(a2, c0, -c1), -c2) * a3;
    float y_rat = a + num / fma(a2, d0, d1);

    /* 1 < |x| <= 10: 1 - 2 / (exp(2|x|) + 1). Clamped so that the integer part stays in range
       (and NaN becomes a number) for inputs whose result is taken from another branch. */
    float ae = a;
    if (!(ae <= 10.0f))
        ae = 10.0f;
    if (ae < 1.0f)
        ae = 1.0f;
    float a2x = ae + ae;
    int n = (int)(a2x * TANH_INV_LN2_32 + 0.5f);
    float nf = (float)n;
    float mnf = (float)(-n);
    float hi = fma(-nf, TANH_LN2_32_HI, a2x);
    float r = fma(mnf, TANH_LN2_32_LO, hi);
    float q = fma(r * r, fma(r, TANH_SIXTH, 0.5f), mnf * TANH_LN2_32_LO) + hi;
    int j = n & 31;
    int m = n >> 5;
    int m1 = m >> 1;
    float t1 = as_float(TANH_EXP2_HI[j]);
    float t2 = as_float(TANH_EXP2_LO[j]);
    float e = (fma(t2 + t1, q, t2) + t1) * as_float((uint)((m1 + 127) << 23));
    float big = fma(as_float((uint)((m - m1 + 127) << 23)), e, 1.0f);
    float y_exp = 1.0f - 2.0f / big;

    float y = a <= 1.0f ? y_rat : y_exp;
    if (a > 10.0f)
        y = 1.0f;
    float res = s * y;
    if (abits < 0x39000000u) /* |x| < 2^-13, also 0 and denormals */
        res = x;
    if (abits > 0x7F800000u) /* NaN: the input, made quiet */
        res = as_float(bits | 0x00400000u);
    return res;
}

/* expf constants: 64/ln2, ln2/64, the cubic's coefficients 1/6 and 1/2, the overflow and underflow
   limits of x * 64/ln2, and 1.5 * 2^52, which rounds a double to an integer when added and subtracted. */
#define EXP_INV_LN2_64 as_double(0x40571547652B82FEul)
#define EXP_LN2_64 as_double(0x3F862E42FEFA39EFul)
#define EXP_C2 as_double(0x3FC5555555555555ul)
#define EXP_C1 as_double(0x3FE0000000000000ul)
#define EXP_OVER 8192.0
#define EXP_UNDER -9600.0
#define EXP_ROUND 6755399441055744.0

/* 2^(j/64) */
__constant ulong EXP_EXP2_64[64] = {
    0x3FF0000000000000ul, 0x3FF02C9A3E778061ul, 0x3FF059B0D3158574ul, 0x3FF0874518759BC8ul,
    0x3FF0B5586CF9890Ful, 0x3FF0E3EC32D3D1A2ul, 0x3FF11301D0125B51ul, 0x3FF1429AAEA92DE0ul,
    0x3FF172B83C7D517Bul, 0x3FF1A35BEB6FCB75ul, 0x3FF1D4873168B9AAul, 0x3FF2063B88628CD6ul,
    0x3FF2387A6E756238ul, 0x3FF26B4565E27CDDul, 0x3FF29E9DF51FDEE1ul, 0x3FF2D285A6E4030Bul,
    0x3FF306FE0A31B715ul, 0x3FF33C08B26416FFul, 0x3FF371A7373AA9CBul, 0x3FF3A7DB34E59FF7ul,
    0x3FF3DEA64C123422ul, 0x3FF4160A21F72E2Aul, 0x3FF44E086061892Dul, 0x3FF486A2B5C13CD0ul,
    0x3FF4BFDAD5362A27ul, 0x3FF4F9B2769D2CA7ul, 0x3FF5342B569D4F82ul, 0x3FF56F4736B527DAul,
    0x3FF5AB07DD485429ul, 0x3FF5E76F15AD2148ul, 0x3FF6247EB03A5585ul, 0x3FF6623882552225ul,
    0x3FF6A09E667F3BCDul, 0x3FF6DFB23C651A2Ful, 0x3FF71F75E8EC5F74ul, 0x3FF75FEB564267C9ul,
    0x3FF7A11473EB0187ul, 0x3FF7E2F336CF4E62ul, 0x3FF82589994CCE13ul, 0x3FF868D99B4492EDul,
    0x3FF8ACE5422AA0DBul, 0x3FF8F1AE99157736ul, 0x3FF93737B0CDC5E5ul, 0x3FF97D829FDE4E50ul,
    0x3FF9C49182A3F090ul, 0x3FFA0C667B5DE565ul, 0x3FFA5503B23E255Dul, 0x3FFA9E6B5579FDBFul,
    0x3FFAE89F995AD3ADul, 0x3FFB33A2B84F15FBul, 0x3FFB7F76F2FB5E47ul, 0x3FFBCC1E904BC1D2ul,
    0x3FFC199BDD85529Cul, 0x3FFC67F12E57D14Bul, 0x3FFCB720DCEF9069ul, 0x3FFD072D4A07897Cul,
    0x3FFD5818DCFBA487ul, 0x3FFDA9E603DB3285ul, 0x3FFDFC97337B9B5Ful, 0x3FFE502EE78B3FF6ul,
    0x3FFEA4AFA2A490DAul, 0x3FFEFA1BEE615A27ul, 0x3FFF50765B6E4540ul, 0x3FFFA7C1819E90D8ul,
};

/* np.exp of a float32, bit for bit as ucrtbase's expf computes it. */
float exp32(float x)
{
    double xd = (double)x;
    double y = xd * EXP_INV_LN2_64;
    double yc = y; /* clamped like ae in tanh32 */
    if (!(yc >= EXP_UNDER - 1.0))
        yc = EXP_UNDER - 1.0;
    if (yc > EXP_OVER + 1.0)
        yc = EXP_OVER + 1.0;
    double k = (yc + EXP_ROUND) - EXP_ROUND;
    long n = (long)k;
    double r = fma(-k, EXP_LN2_64, xd);
    long j = n & 63;
    long m = (n - j) >> 6;
    double t = as_double(EXP_EXP2_64[j]);
    double e = fma(t, fma(fma(r, EXP_C2, EXP_C1), r * r, r), t);
    float res = (float)(e * as_double((ulong)(m + 1023) << 52));
    if (y >= EXP_OVER)
        res = INFINITY;
    if (y < EXP_UNDER)
        res = 0.0f;
    uint bits = as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) /* NaN: the input, made quiet */
        res = as_float(bits | 0x00400000u);
    return res;
}

/* logf constants, by bit pattern as stored in ucrtbase: ln2 in a high part (its last 12 bits zero)
   and a low part, the series coefficient 1/3, and for |x - 1| < 1/16 the coefficients 1/12 and 1/80. */
#define LOG_LN2_HI as_float(0x3F317000u)
#define LOG_LN2_LO as_float(0x3805FDF4u)
#define LOG_THIRD as_float(0x3EAAAAABu)
#define LOG_TWELFTH as_float(0x3DAAAAABu)
#define LOG_EIGHTIETH as_float(0x3C4CCCCDu)
#define LOG_SIXTEENTH as_float(0x3D800000u)

/* For c = 1/2 + j/256, j = 0..128: 1/c, and log(2c) in a high part (last 12 bits zero) and a low part. */
__constant uint LOG_INV[129] = {
    0x40000000u, 0x3FFE03F8u, 0x3FFC0FC1u, 0x3FFA232Du, 0x3FF83E10u, 0x3FF6603Eu, 0x3FF4898Du, 0x3FF2B9D6u,
    0x3FF0F0F1u, 0x3FEF2EB7u, 0x3FED7304u, 0x3FEBBDB3u, 0x3FEA0EA1u, 0x3FE865ACu, 0x3FE6C2B4u, 0x3FE52598u,
    0x3FE38E39u, 0x3FE1FC78u, 0x3FE07038u, 0x3FDEE95Cu, 0x3FDD67C9u, 0x3FDBEB62u, 0x3FDA740Eu, 0x3FD901B2u,
    0x3FD79436u, 0x3FD62B81u, 0x3FD4C77Bu, 0x3FD3680Du, 0x3FD20D21u, 0x3FD0B6A0u, 0x3FCF6475u, 0x3FCE168Au,
    0x3FCCCCCDu, 0x3FCB8728u, 0x3FCA4588u, 0x3FC907DAu, 0x3FC7CE0Cu, 0x3FC6980Cu, 0x3FC565C8u, 0x3FC43730u,
    0x3FC30C31u, 0x3FC1E4BCu, 0x3FC0C0C1u, 0x3FBFA030u, 0x3FBE82FAu, 0x3FBD6910u, 0x3FBC5264u, 0x3FBB3EE7u,
    0x3FBA2E8Cu, 0x3FB92144u, 0x3FB81703u, 0x3FB70FBBu, 0x3FB60B61u, 0x3FB509E7u, 0x3FB40B41u, 0x3FB30F63u,
    0x3FB21643u, 0x3FB11FD4u, 0x3FB02C0Bu, 0x3FAF3ADEu, 0x3FAE4C41u, 0x3FAD602Bu, 0x3FAC7692u, 0x3FAB8F6Au,
    0x3FAAAAABu, 0x3FA9C84Au, 0x3FA8E83Fu, 0x3FA80A81u, 0x3FA72F05u, 0x3FA655C4u, 0x3FA57EB5u, 0x3FA4A9CFu,
    0x3FA3D70Au, 0x3FA3065Eu, 0x3FA237C3u, 0x3FA16B31u, 0x3FA0A0A1u, 0x3F9FD80Au, 0x3F9F1166u, 0x3F9E4CADu,
    0x3F9D89D9u, 0x3F9CC8E1u, 0x3F9C09C1u, 0x3F9B4C70u, 0x3F9A90E8u, 0x3F99D723u, 0x3F991F1Au, 0x3F9868C8u,
    0x3F97B426u, 0x3F97012Eu, 0x3F964FDAu, 0x3F95A025u, 0x3F94F209u, 0x3F944581u, 0x3F939A86u, 0x3F92F114u,
    0x3F924925u, 0x3F91A2B4u, 0x3F90FDBCu, 0x3F905A38u, 0x3F8FB824u, 0x3F8F177Au, 0x3F8E7835u, 0x3F8DDA52u,
    0x3F8D3DCBu, 0x3F8CA29Cu, 0x3F8C08C1u, 0x3F8B7034u, 0x3F8AD8F3u, 0x3F8A42F8u, 0x3F89AE41u, 0x3F891AC7u,
    0x3F888889u, 0x3F87F781u, 0x3F8767ABu, 0x3F86D905u, 0x3F864B8Au, 0x3F85BF37u, 0x3F853408u, 0x3F84A9FAu,
    0x3F842108u, 0x3F839930u, 0x3F83126Fu, 0x3F828CC0u, 0x3F820821u, 0x3F81848Eu, 0x3F810204u, 0x3F808081u,
    0x3F800000u,
};
__constant uint LOG_HI[129] = {
    0x00000000u, 0x3BFF0000u, 0x3C7E0000u, 0x3CBDC000u, 0x3CFC1000u, 0x3D1CF000u, 0x3D3BA000u, 0x3D5A1000u,
    0x3D785000u, 0x3D8B2000u, 0x3D9A0000u, 0x3DA8D000u, 0x3DB78000u, 0x3DC61000u, 0x3DD49000u, 0x3DE2F000u,
    0x3DF13000u, 0x3DFF6000u, 0x3E06B000u, 0x3E0DB000u, 0x3E14A000u, 0x3E1B8000u, 0x3E226000u, 0x3E293000u,
    0x3E2FF000u, 0x3E36B000u, 0x3E3D5000u, 0x3E43F000u, 0x3E4A9000u, 0x3E511000u, 0x3E579000u, 0x3E5E1000u,
    0x3E647000u, 0x3E6AE000u, 0x3E713000u, 0x3E778000u, 0x3E7DC000u, 0x3E820000u, 0x3E851000u, 0x3E882000u,
    0x3E8B3000u, 0x3E8E4000u, 0x3E914000u, 0x3E944000u, 0x3E974000u, 0x3E9A3000u, 0x3E9D3000u, 0x3EA02000u,
    0x3EA30000u, 0x3EA5F000u, 0x3EA8D000u, 0x3EABB000u, 0x3EAE8000u, 0x3EB16000u, 0x3EB43000u, 0x3EB70000u,
    0x3EB9C000u, 0x3EBC9000u, 0x3EBF5000u, 0x3EC21000u, 0x3EC4D000u, 0x3EC78000u, 0x3ECA3000u, 0x3ECCE000u,
    0x3ECF9000u, 0x3ED24000u, 0x3ED4E000u, 0x3ED78000u, 0x3EDA2000u, 0x3EDCC000u, 0x3EDF5000u, 0x3EE1E000u,
    0x3EE47000u, 0x3EE70000u, 0x3EE99000u, 0x3EEC1000u, 0x3EEEA000u, 0x3EF12000u, 0x3EF3A000u, 0x3EF61000u,
    0x3EF89000u, 0x3EFB0000u, 0x3EFD7000u, 0x3EFFE000u, 0x3F012000u, 0x3F025000u, 0x3F039000u, 0x3F04C000u,
    0x3F05F000u, 0x3F072000u, 0x3F084000u, 0x3F097000u, 0x3F0AA000u, 0x3F0BC000u, 0x3F0CF000u, 0x3F0E1000u,
    0x3F0F4000u, 0x3F106000u, 0x3F118000u, 0x3F12A000u, 0x3F13C000u, 0x3F14E000u, 0x3F160000u, 0x3F172000u,
    0x3F183000u, 0x3F195000u, 0x3F1A7000u, 0x3F1B8000u, 0x3F1C9000u, 0x3F1DB000u, 0x3F1EC000u, 0x3F1FD000u,
    0x3F20E000u, 0x3F21F000u, 0x3F230000u, 0x3F241000u, 0x3F252000u, 0x3F263000u, 0x3F273000u, 0x3F284000u,
    0x3F295000u, 0x3F2A5000u, 0x3F2B5000u, 0x3F2C6000u, 0x3F2D6000u, 0x3F2E6000u, 0x3F2F7000u, 0x3F307000u,
    0x3F317000u,
};
__constant uint LOG_LO[129] = {
    0x00000000u, 0x3429AC41u, 0x35A8B0FCu, 0x368D83EAu, 0x361B0E78u, 0x3687B9FEu, 0x3631EC65u, 0x36DD7119u,
    0x35C30045u, 0x379B7751u, 0x37EBCB0Du, 0x37839F83u, 0x37528AE5u, 0x37A2EB18u, 0x36DA7495u, 0x36A91EB7u,
    0x3783B715u, 0x371131DBu, 0x383F3E68u, 0x38156A97u, 0x38297C0Fu, 0x387E100Fu, 0x3815B665u, 0x37E5E3A1u,
    0x38183853u, 0x35FE719Du, 0x38448108u, 0x38503290u, 0x373539E8u, 0x385E0FF1u, 0x3864A740u, 0x3786742Du,
    0x387BE3CDu, 0x3685AD3Eu, 0x3803B715u, 0x37ADCBDCu, 0x380C36AFu, 0x371652D3u, 0x38927139u, 0x38C5FCD7u,
    0x38AE55D5u, 0x3818C169u, 0x38A0FDE7u, 0x38AD09EFu, 0x3862BAE1u, 0x38EECD4Cu, 0x3798AAD2u, 0x37421A1Au,
    0x38C5E10Eu, 0x37BF2AEEu, 0x382D872Du, 0x37EE2E8Au, 0x38DEDFACu, 0x3802F2B9u, 0x38481E9Bu, 0x380EAA2Bu,
    0x38EBFB5Du, 0x38255FDDu, 0x38783B82u, 0x3851DA1Eu, 0x374E1B05u, 0x388F439Bu, 0x38CA0E10u, 0x38CAC08Bu,
    0x3891F65Fu, 0x378121CBu, 0x386C9A9Au, 0x38949923u, 0x38777BCCu, 0x37B12D26u, 0x38A6CED3u, 0x38EBD3E6u,
    0x38FBE3CDu, 0x38D785C2u, 0x387E7E00u, 0x38F392C5u, 0x37D40983u, 0x38081A7Cu, 0x3784C3ADu, 0x38CCE923u,
    0x380F5FAFu, 0x3891FD38u, 0x38AC47BCu, 0x3897042Bu, 0x392952D2u, 0x396FCED4u, 0x37F97073u, 0x385E9EAEu,
    0x3865C84Au, 0x38130BA3u, 0x3979CF16u, 0x3938CAC9u, 0x38C3D2F4u, 0x39755DECu, 0x38E6B467u, 0x395C0FB8u,
    0x383EBCE0u, 0x38DCD192u, 0x39186BDFu, 0x392DE74Cu, 0x392F0944u, 0x391BFF61u, 0x38E9ED44u, 0x38686DC8u,
    0x396B99A7u, 0x39099C89u, 0x37A27673u, 0x390BDAA3u, 0x397069ABu, 0x388449FFu, 0x39013538u, 0x392DC268u,
    0x3947F423u, 0x394FF17Cu, 0x3945E10Eu, 0x3929E8F5u, 0x38F85DB0u, 0x38735F99u, 0x396C08DBu, 0x3909E600u,
    0x37B4996Fu, 0x391233CCu, 0x397CEAD9u, 0x38ADB5CDu, 0x3920261Au, 0x3958EE36u, 0x35AA4905u, 0x37CBD11Eu,
    0x3805FDF4u,
};

/* np.log of a float32, bit for bit as ucrtbase's logf computes it. */
float log32(float x)
{
    uint bits = as_uint(x);
    uint abits = bits & 0x7FFFFFFFu;
    uint mant = abits & 0x007FFFFFu;
    float e = (float)((int)(abits >> 23) - 127);
    /* denormals: 1.m - 1 is x * 2^126 exactly, a normal number, whose exponent is 126 too large */
    uint norm = as_uint(as_float(mant | 0x3F800000u) - 1.0f);
    if (abits < 0x00800000u) {
        mant = norm & 0x007FFFFFu;
        e = (float)((int)(norm >> 23) - 253);
    }

    /* x = 2^e * 2f with f in [1/2, 1), c the nearest point of the grid 1/2 + j/256 and
       r = (c - f) / c: log x = e ln2 + log(2c) + log(1 - r), log(1 - r) = -(r + r^2/2 + r^3/3) */
    uint j = (mant >> 16) + ((mant >> 15) & 1u);
    float f = as_float(mant | 0x3F000000u);
    float c = as_float((j << 16) | 0x3F000000u);
    float r = (c - f) * as_float(LOG_INV[j]);
    float q = fma(fma(r, LOG_THIRD, 0.5f), r * r, r);
    float y_far = fma(e, LOG_LN2_HI, as_float(LOG_HI[j])) + (fma(e, LOG_LN2_LO, -q) + as_float(LOG_LO[j]));

    /* |x - 1| < 1/16: log x = 2 atanh(u / (2 + u)) = v + v^3 (1/12 + v^2/80), with u = x - 1,
       s = u / (2 + u), v = 2s, and v written as u - u s */
    float u = x - 1.0f;
    float s = u / (2.0f + u);
    float v = s + s;
    float w = v * v;
    float y_near = u + fma(v * w, fma(LOG_EIGHTIETH, w, LOG_TWELFTH), -(u * s));

    float y = fabs(u) < LOG_SIXTEENTH ? y_near : y_far;
    if (x == 0.0f) /* also -0 */
        y = -INFINITY;
    if (x < 0.0f) /* also -inf: the negative quiet NaN */
        y = as_float(0xFFC00000u);
    if (bits == 0x7F800000u)
        y = x;
    if (abits > 0x7F800000u) /* NaN: the input, made quiet */
        y = as_float(bits | 0x00400000u);
    return y;
}
