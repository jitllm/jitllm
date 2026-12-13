//go:build !race

package engine

// raceEnabled mirrors bench/guard_{race,norace}.go: the detector's
// instrumentation allocates, so an allocation count is not asserted under
// -race.
const raceEnabled = false
