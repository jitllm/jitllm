package server

// rowOwes is what the row's settle waits on: the blocks relocation sent
// home that the memory watch has not taken back.
func rowOwes(lm *LoadedModel) int { return lm.owes() }
