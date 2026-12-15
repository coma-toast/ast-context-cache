package dashboard

import "github.com/coma-toast/dragonfly/internal/db"

func usageDBReady() bool   { return db.DB != nil }
func indexDBReady() bool   { return db.IndexDB != nil }
func contextDBReady() bool { return db.ContextDB != nil }
