//go:build !race

package server

// raceEnabled mirrors the engine's: the detector's instrumentation
// allocates, and under -race sync.Pool drops items at random, so an
// allocation count is not asserted under -race.
const raceEnabled = false
