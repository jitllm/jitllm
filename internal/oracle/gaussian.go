package oracle

import "math"

// Philox2x32 is Random123's philox2x32 over counter (c0, c1) keyed by k,
// rounds of them: each round's 64-bit product of the multiplier and the
// first word, its high half xored with the key and the second word, its low
// half the new second word; the key bumped before every round past the
// first.
func Philox2x32(c0, c1, k uint32, rounds int) (uint32, uint32) {
	for r := range rounds {
		if r > 0 {
			k += 0x9E3779B9
		}
		p := uint64(0xD256D193) * uint64(c0)
		c0, c1 = uint32(p>>32)^k^c1, uint32(p)
	}
	return c0, c1
}

// Gaussian is graph.OpGaussian's definition in float64: n standard normals,
// element i Philox2x32 of rounds over (i, draw) keyed by seed, each word's
// top 24 bits over 2^24 (u1, u2) through Box-Muller,
// sqrt(-2 ln(1 - u1)) cos(2 pi u2).
func Gaussian(seed, draw uint32, n, rounds int) []float64 {
	out := make([]float64, n)
	for i := range out {
		a, b := Philox2x32(uint32(i), draw, seed, rounds)
		u1, u2 := float64(a>>8)/(1<<24), float64(b>>8)/(1<<24)
		out[i] = math.Sqrt(-2*math.Log(1-u1)) * math.Cos(2*math.Pi*u2)
	}
	return out
}

// GaussianBand is how far a composed normal sits from its float64
// definition at most: the uniforms are exact, and the f32 logarithm and
// cosine (each within a few ulp, the cosine's argument rounded once) and
// the square root move the product by under 1e-5 at the largest normal a
// 24-bit uniform reaches (sqrt(2 ln 2^24), 5.77).
const GaussianBand = 1e-5
