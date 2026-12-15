package embedqueue

// ProjectBusy reports whether an embed job for the project is running right now.
// Dormancy never drops an index in that state. Work that is only queued or
// waiting for a retry does not count: it is dropped with the index, and an
// embedder that is down would otherwise keep an idle project indexed forever.
func ProjectBusy(projectPath string) bool {
	return projectPath != "" && projectInFlight(projectPath) > 0
}
