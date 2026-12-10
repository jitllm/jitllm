package composer

// PooledKeep is pooledOracle for a gate outside the package: the positions
// a pooled selection of blocks of b, k kept, keeps over n positions of keys,
// departing from the definition by fault (a pooledFault).
func PooledKeep(b, k, nrot int, neox bool, hi, di, off int, keys [][]float32, iq, w []float32, n, fault int) []bool {
	return pooledOracle(pooledCase{Hi: hi, Di: di, Off: off, B: b, K: k, NRot: nrot, Neox: neox}, keys, iq, w, n, pooledFault(fault))
}

// PooledKey is pooledKey for a gate outside the package: block blk's pooled
// key of keys, its Di elements at off normed by w and turned by a rotary of
// nrot (NEOX where neox), of blocks of b.
func PooledKey(b, nrot int, neox bool, di, off int, keys [][]float32, w []float32, blk int) []float64 {
	return pooledKey(pooledCase{Di: di, Off: off, B: b, NRot: nrot, Neox: neox}, keys, w, blk, pooledExact)
}
