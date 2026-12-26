package cpudev

// EntryForms is every class's entry and band forms, then the head's and each
// tap's: the forms a picture's rows pass through on the CPU apart from its
// blocks.
func (st *Statement) EntryForms() []*Form {
	var fs []*Form
	for _, m := range st.entry {
		for _, f := range m {
			fs = append(fs, f)
		}
	}
	for _, m := range st.band {
		for _, f := range m {
			fs = append(fs, f)
		}
	}
	fs = append(fs, st.head)
	return append(fs, st.taps...)
}

// HeadForm is the head's form.
func (st *Statement) HeadForm() *Form { return st.head }
