package components

import (
	"time"

	"github.com/coma-toast/ast-context-cache/internal/sys"
)

type EmbedActivityItem struct {
	File        string
	ProjectPath string
	Pool        string // "primary" | "aux" for in-progress; empty for recent
}

type IndexHealth struct {
	TotalSymbols             int
	TotalFiles               int
	TotalEdges               int
	TotalVectors             int
	VectorMemMB              float64
	MemoryMB                 float64
	DiskMB                   float64
	WalMB                    float64
	WalSize                  string
	CPUPercent               float64
	FDAvailable              bool
	OpenFDs                  int
	FDSoftLimit              uint64
	FDLevel                  string
	WatchBackend             string
	LoadAvgAvailable         bool
	LoadAvg1                 float64
	LoadAvg5                 float64
	LoadAvg15                float64
	DiskSize                 string
	DiskReadMBps             float64
	DiskWriteMBps            float64
	SSDModel                 string
	SSDSmartStatus           string
	SSDSmartSource           string
	SSDProtocol              string
	SSDCapacity              string
	SSDFreeSpace             string
	SSDExternal              bool
	SSDSolidState            bool
	SSDTrim                  bool
	SSDAvailable             bool
	SSDWearUsedPct           int
	SSDSparePct              int
	SSDDataWrittenTB         float64
	SSDTemperatureC          float64
	Watchers                 []WatcherInfo
	EmbedQueued              int
	EmbedPending             int
	EmbedPendingPeak         int
	EmbedFailed              int64
	EmbedHighQueued          int
	EmbedLowQueued           int
	EmbedHighCap             int
	EmbedLowCap              int
	EmbedPendingQueued       int
	EmbedPendingQueueCap     int
	EmbedActive              int
	EmbedActivePrimary       int
	EmbedAuxActive           int
	EmbedWorkers             int
	EmbedWorkersEffective    int
	EmbedWorkersLive         int
	EmbedWorkerMax           int
	EmbedAuxWorkers          int
	EmbedAuxWorkersEffective int
	EmbedAuxWorkersLive      int
	EmbedAuxWorkerMax        int
	EmbedAuxBackend          string
	EmbedAuxModel            string
	EmbedAuxEnabled          bool
	// EmbedAuxLocal is true when catch-up embeds on this machine (onnx); EmbedAuxDevice names
	// the hardware (Neural Engine, GPU, CPU, ...) or the remote backend.
	EmbedAuxLocal          bool
	EmbedAuxDevice         string
	EmbedAuxLoaded         bool   // a local ONNX session is open right now
	EmbedAuxLoading        bool   // a local ONNX session is being opened
	EmbedAuxLoadedDevice   string // device of the open session (after any CPU fallback)
	EmbedAuxSharesPrimary  bool   // aux workers reuse the primary embedder
	EmbedComplete          int64
	EmbedThroughput        int64
	PinnedCount            int
	FilteredProject        string
	EmbedBackend           string
	EmbedModel             string
	EmbedRuntime           string
	EmbedEndpoint          string
	EmbedDim               int
	EmbedderState          string
	EmbedderError          string
	EmbedLoaded            bool
	EmbedRecent            []EmbedActivityItem
	EmbedInProgress        []EmbedActivityItem
	EmbedConfiguredBackend string
	EmbedConfiguredModel   string
	EmbedInSync            bool
	WALMaintenanceActive   bool
	WALMaintenancePhase    string
	WALMaintenanceMode     string
	WALMaintenanceReason   string
	WALMaintenanceStarted  time.Time
	WALWalStartBytes       int64
	WALWalCurrentBytes     int64
	WALBusyStreak          int32
	WALInFlight            int64
	WALLastBusy            int
	WALPressure            string
	DriveDisconnected      bool
	DriveDisconnectedPath  string
	LastAutoRecoverUnix    int64
	// Disks are the disk card's per-disk rows; today only host disks from smartctl_exporter.
	Disks []sys.DiskInfo
	// HostDiskURLSet: host_disk_health_url is set. HostDiskError is why the latest poll failed
	// (Disks then hold the last good sample, taken at HostDiskSampledUnix).
	HostDiskURLSet      bool
	HostDiskError       string
	HostDiskSampledUnix int64
	// HostDiskGuest: this instance runs in a container or VM, so it cannot read SMART itself.
	HostDiskGuest bool
}

type WatcherInfo struct {
	ProjectPath string
	Name        string
	Label       string
	Workspace   string
	Active      bool
	LinkedCount int
	// Pinned projects sort first in the File watchers lists.
	Pinned bool
	// LastActivity is the watcher's newest file event (RFC 3339); empty when it has seen none.
	LastActivity string
}

type IndexDocSource struct {
	ID         int
	Name       string
	Type       string
	URL        string
	Age        string
	Stale      bool
	Refreshing bool
}
