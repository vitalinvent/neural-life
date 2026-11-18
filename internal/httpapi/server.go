package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"neural-life/internal/engine"
	"neural-life/internal/persistence"
	"neural-life/internal/rules"
	"neural-life/internal/webui"
)

type Server struct {
	engine        *engine.Engine
	checkpointDir string
	store         *persistence.Store
	mux           *http.ServeMux
}

func New(e *engine.Engine, checkpointDir string, stores ...*persistence.Store) *Server {
	s := &Server{engine: e, checkpointDir: checkpointDir, mux: http.NewServeMux()}
	if len(stores) > 0 {
		s.store = stores[0]
	}
	s.routes()
	return s
}
func (s *Server) Handler() http.Handler { return s.mux }

func (s *Server) routes() {
	s.mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, 200, map[string]any{"ok": true}) })
	s.mux.HandleFunc("/metrics", s.handleMetrics)
	s.mux.HandleFunc("/api/status", s.handleStatus)
	s.mux.HandleFunc("/api/config", s.handleConfig)
	s.mux.HandleFunc("/api/saved-configs", s.handleSavedConfigs)
	s.mux.HandleFunc("/api/saved-configs/", s.handleSavedConfigItem)
	s.mux.HandleFunc("/api/rules", s.handleRules)
	s.mux.HandleFunc("/api/rules/", s.handleRuleItem)
	s.mux.HandleFunc("/api/rules/activate", s.handleActivateRule)
	s.mux.HandleFunc("/api/species", s.handleSpecies)
	s.mux.HandleFunc("/api/species/stats", s.handleSpeciesStats)
	s.mux.HandleFunc("/api/frame", s.handleFrame)
	s.mux.HandleFunc("/api/cells/", s.handleCell)
	s.mux.HandleFunc("/api/control/start", s.handleStart)
	s.mux.HandleFunc("/api/control/pause", s.handlePause)
	s.mux.HandleFunc("/api/control/stop", s.handleStop)
	s.mux.HandleFunc("/api/control/step", s.handleStep)
	s.mux.HandleFunc("/api/control/reset", s.handleReset)
	s.mux.HandleFunc("/api/checkpoints", s.handleCheckpoints)
	s.mux.HandleFunc("/api/checkpoints/save", s.handleSaveCheckpoint)
	s.mux.HandleFunc("/api/checkpoints/load", s.handleLoadCheckpoint)
	s.mux.Handle("/assets/", webui.Handler())
	s.mux.Handle("/", webui.Handler())
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleConfig(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, 200, s.engine.Config())
	case http.MethodPost:
		var req struct {
			TargetTPS         *float64                  `json:"targetTps"`
			Workers           *int                      `json:"workers"`
			MutationRate      *float64                  `json:"mutationRate"`
			MutationStrength  *float64                  `json:"mutationStrength"`
			SurvivalThreshold *float64                  `json:"survivalThreshold"`
			BirthThreshold    *float64                  `json:"birthThreshold"`
			EnergyDrain       *float64                  `json:"energyDrain"`
			EnergyRecovery    *float64                  `json:"energyRecovery"`
			InitialMode       *string                   `json:"initialMode"`
			Species           *[]engine.Species         `json:"species"`
			TraitDefinitions  *[]engine.TraitDefinition `json:"traitDefinitions"`
			BackendMode       *string                   `json:"backendMode"`
		}
		if err := decodeJSON(r, &req); err != nil {
			writeError(w, 400, err)
			return
		}
		c := s.engine.Config()
		if req.TargetTPS != nil {
			c.TargetTPS = *req.TargetTPS
		}
		if req.Workers != nil {
			c.Workers = *req.Workers
		}
		if req.MutationRate != nil {
			c.MutationRate = *req.MutationRate
		}
		if req.MutationStrength != nil {
			c.MutationStrength = *req.MutationStrength
		}
		if req.SurvivalThreshold != nil {
			c.SurvivalThreshold = *req.SurvivalThreshold
		}
		if req.BirthThreshold != nil {
			c.BirthThreshold = *req.BirthThreshold
		}
		if req.EnergyDrain != nil {
			c.EnergyDrain = *req.EnergyDrain
		}
		if req.EnergyRecovery != nil {
			c.EnergyRecovery = *req.EnergyRecovery
		}
		if req.InitialMode != nil {
			c.InitialMode = *req.InitialMode
		}
		if req.Species != nil {
			c.Species = *req.Species
		}
		if req.TraitDefinitions != nil {
			c.TraitDefinitions = *req.TraitDefinitions
		}
		if req.BackendMode != nil {
			c.BackendMode = *req.BackendMode
		}
		if err := s.engine.UpdateLiveConfig(c); err != nil {
			writeError(w, 400, err)
			return
		}
		writeJSON(w, 200, s.engine.Status())
	default:
		methodNotAllowed(w)
	}
}
func (s *Server) handleFrame(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Frame-Format", "NLF2")
	_, _ = w.Write(s.engine.Frame())
}
func (s *Server) handleCell(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	idText := strings.TrimPrefix(r.URL.Path, "/api/cells/")
	id, err := strconv.Atoi(idText)
	if err != nil {
		writeError(w, 400, errors.New("cell id must be an integer"))
		return
	}
	cell, err := s.engine.Cell(id)
	if err != nil {
		writeError(w, 404, err)
		return
	}
	writeJSON(w, 200, cell)
}
func (s *Server) handleStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	s.engine.Start()
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handlePause(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	s.engine.Pause()
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	path, err := s.engine.SaveCheckpoint(s.checkpointDir, "autosave")
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "checkpoint": path, "status": s.engine.Status()})
}

func (s *Server) handleStep(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	if err := s.engine.Step(); err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleReset(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	cfg := s.engine.Config()
	var req struct {
		Width          *int     `json:"width"`
		Height         *int     `json:"height"`
		InitialDensity *float64 `json:"initialDensity"`
		Seed           *int64   `json:"seed"`
		InitialMode    *string  `json:"initialMode"`
	}
	if r.Body != nil && r.ContentLength != 0 {
		if err := decodeJSON(r, &req); err != nil {
			writeError(w, 400, err)
			return
		}
	}
	if req.Width != nil {
		cfg.Width = *req.Width
	}
	if req.Height != nil {
		cfg.Height = *req.Height
	}
	if req.InitialDensity != nil {
		cfg.InitialDensity = *req.InitialDensity
	}
	if req.Seed != nil {
		cfg.Seed = *req.Seed
	}
	if req.InitialMode != nil {
		cfg.InitialMode = *req.InitialMode
	}
	if err := s.engine.Reset(cfg); err != nil {
		writeError(w, 400, err)
		return
	}
	writeJSON(w, 200, s.engine.Status())
}
func (s *Server) handleCheckpoints(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	items, err := s.engine.ListCheckpoints(s.checkpointDir)
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"items": items})
}
func (s *Server) handleSaveCheckpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, 400, err)
		return
	}
	path, err := s.engine.SaveCheckpoint(s.checkpointDir, req.Name)
	if err != nil {
		writeError(w, 500, err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "name": strings.TrimSuffix(path[strings.LastIndex(path, "/")+1:], ".nlc"), "file": path, "status": s.engine.Status()})
}
func (s *Server) handleLoadCheckpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, 400, err)
		return
	}
	if err := s.engine.LoadCheckpoint(s.checkpointDir, req.Name); err != nil {
		writeError(w, 400, err)
		return
	}
	s.restoreActiveRule()
	writeJSON(w, 200, map[string]any{"ok": true, "status": s.engine.Status()})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	st := s.engine.Status()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_, _ = fmt.Fprintf(w, "# HELP neural_life_generation Current generation number.\n# TYPE neural_life_generation gauge\nneural_life_generation %d\n", st.Generation)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_alive_cells Number of living cells.\n# TYPE neural_life_alive_cells gauge\nneural_life_alive_cells %d\n", st.Alive)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_cells_total Total cells in the grid.\n# TYPE neural_life_cells_total gauge\nneural_life_cells_total %d\n", st.Cells)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_step_duration_seconds Duration of the last generation step.\n# TYPE neural_life_step_duration_seconds gauge\nneural_life_step_duration_seconds %f\n", st.LastStepMS/1000)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_model_bytes Total bytes used by dense neural parameters.\n# TYPE neural_life_model_bytes gauge\nneural_life_model_bytes %d\n", st.TotalModelBytes)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_running Whether the engine is running.\n# TYPE neural_life_running gauge\nneural_life_running %d\n", boolInt(st.Running))
	_, _ = fmt.Fprintf(w, "# HELP neural_life_actual_tps Observed completed generations per second, including scheduler wait time.\n# TYPE neural_life_actual_tps gauge\nneural_life_actual_tps %f\n", st.ActualTPS)
	_, _ = fmt.Fprintf(w, "# HELP neural_life_gpu_active Whether CUDA inference is active.\n# TYPE neural_life_gpu_active gauge\nneural_life_gpu_active %d\n", boolInt(st.Backend == "CUDA"))
	stats := s.engine.SpeciesStatistics()
	_, _ = fmt.Fprintln(w, "# HELP neural_life_species_population Living cells by species ID.\n# TYPE neural_life_species_population gauge")
	_, _ = fmt.Fprintln(w, "# HELP neural_life_species_births_total Cumulative births by species ID.\n# TYPE neural_life_species_births_total counter")
	_, _ = fmt.Fprintln(w, "# HELP neural_life_species_deaths_total Cumulative deaths by species ID.\n# TYPE neural_life_species_deaths_total counter")
	_, _ = fmt.Fprintln(w, "# HELP neural_life_species_eaten_total Cells eaten by predators of species ID.\n# TYPE neural_life_species_eaten_total counter")
	for _, item := range stats {
		_, _ = fmt.Fprintf(w, "neural_life_species_population{species_id=\"%d\"} %d\nneural_life_species_births_total{species_id=\"%d\"} %d\nneural_life_species_deaths_total{species_id=\"%d\"} %d\nneural_life_species_eaten_total{species_id=\"%d\"} %d\n", item.ID, item.Count, item.ID, item.Births, item.ID, item.Deaths, item.ID, item.Eaten)
	}
}

func decodeJSON(r *http.Request, v any) error {
	defer r.Body.Close()
	d := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 1<<20))
	d.DisallowUnknownFields()
	return d.Decode(v)
}
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]any{"error": err.Error()})
}
func methodNotAllowed(w http.ResponseWriter) {
	w.Header().Set("Allow", "GET, POST")
	writeError(w, 405, errors.New("method not allowed"))
}
func boolInt(v bool) int {
	if v {
		return 1
	}
	return 0
}

// Keep an explicit reference to time in this package for the JSON checkpoint timestamp contract.
var _ = time.RFC3339

func (s *Server) handleSavedConfigs(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeError(w, 503, errors.New("SQLite store unavailable"))
		return
	}
	switch r.Method {
	case http.MethodGet:
		xs, e := s.store.ListConfigs()
		if e != nil {
			writeError(w, 500, e)
			return
		}
		writeJSON(w, 200, map[string]any{"items": xs})
	case http.MethodPost:
		var req struct {
			ID           int64           `json:"id"`
			Name         string          `json:"name"`
			Description  string          `json:"description"`
			ActiveRuleID *int64          `json:"activeRuleId"`
			Config       json.RawMessage `json:"config"`
		}
		if e := decodeJSON(r, &req); e != nil {
			writeError(w, 400, e)
			return
		}
		if strings.TrimSpace(req.Name) == "" || len(req.Name) > 80 {
			writeError(w, 400, errors.New("name is required (max 80 chars)"))
			return
		}
		if !json.Valid(req.Config) {
			writeError(w, 400, errors.New("config must be valid JSON"))
			return
		}
		x, e := s.store.SaveConfig(persistence.ConfigRecord{ID: req.ID, Name: req.Name, Description: req.Description, Config: req.Config, ActiveRuleID: req.ActiveRuleID})
		if e != nil {
			writeError(w, 400, e)
			return
		}
		writeJSON(w, 201, x)
	default:
		methodNotAllowed(w)
	}
}
func (s *Server) handleSavedConfigItem(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeError(w, 503, errors.New("SQLite store unavailable"))
		return
	}
	tail := strings.TrimPrefix(r.URL.Path, "/api/saved-configs/")
	parts := strings.Split(tail, "/")
	id, e := strconv.ParseInt(parts[0], 10, 64)
	if e != nil {
		writeError(w, 400, e)
		return
	}
	if len(parts) == 2 && parts[1] == "load" && r.Method == http.MethodPost {
		items, er := s.store.ListConfigs()
		if er != nil {
			writeError(w, 500, er)
			return
		}
		for _, x := range items {
			if x.ID == id {
				var c engine.Config
				if er = json.Unmarshal(x.Config, &c); er != nil {
					writeError(w, 400, er)
					return
				}
				if er = s.engine.Reset(c); er != nil {
					writeError(w, 400, er)
					return
				}
				if x.ActiveRuleID == nil || !c.RuleEnabled {
					_ = s.engine.SetInteractionRule("", false)
				}
				if x.ActiveRuleID != nil && c.RuleEnabled {
					rulesList, _ := s.store.ListRules()
					for _, rr := range rulesList {
						if rr.ID == *x.ActiveRuleID {
							if er = s.engine.SetInteractionRule(rr.Code, true); er != nil {
								writeError(w, 400, er)
								return
							}
							cc := s.engine.Config()
							cc.ActiveRuleID = x.ActiveRuleID
							cc.ActiveRuleVersion = rr.Version
							_ = s.engine.UpdateLiveConfig(cc)
						}
					}
				}
				writeJSON(w, 200, map[string]any{"ok": true, "status": s.engine.Status()})
				return
			}
		}
		writeError(w, 404, errors.New("configuration not found"))
		return
	}
	if r.Method == http.MethodDelete {
		if e = s.store.DeleteConfig(id); e != nil {
			writeError(w, 500, e)
			return
		}
		writeJSON(w, 200, map[string]bool{"ok": true})
		return
	}
	methodNotAllowed(w)
}
func (s *Server) handleRules(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeError(w, 503, errors.New("SQLite store unavailable"))
		return
	}
	switch r.Method {
	case http.MethodGet:
		xs, e := s.store.ListRules()
		if e != nil {
			writeError(w, 500, e)
			return
		}
		writeJSON(w, 200, map[string]any{"items": xs})
	case http.MethodPost:
		var x persistence.RuleRecord
		if e := decodeJSON(r, &x); e != nil {
			writeError(w, 400, e)
			return
		}
		if _, e := rules.Compile(x.Code); e != nil {
			writeError(w, 400, e)
			return
		}
		if strings.TrimSpace(x.Name) == "" {
			writeError(w, 400, errors.New("rule name is required"))
			return
		}
		if x.Version == 0 {
			x.Version = 1
		}
		saved, e := s.store.SaveRule(x)
		if e != nil {
			writeError(w, 400, e)
			return
		}
		writeJSON(w, 201, saved)
	default:
		methodNotAllowed(w)
	}
}
func (s *Server) handleRuleItem(w http.ResponseWriter, r *http.Request) {
	if s.store == nil {
		writeError(w, 503, errors.New("SQLite store unavailable"))
		return
	}
	id, e := strconv.ParseInt(strings.TrimPrefix(r.URL.Path, "/api/rules/"), 10, 64)
	if e != nil {
		writeError(w, 400, e)
		return
	}
	if r.Method != http.MethodDelete {
		methodNotAllowed(w)
		return
	}
	c := s.engine.Config()
	if c.ActiveRuleID != nil && *c.ActiveRuleID == id {
		_ = s.engine.SetInteractionRule("", false)
		c = s.engine.Config()
		c.ActiveRuleID = nil
		c.RuleEnabled = false
		_ = s.engine.UpdateLiveConfig(c)
	}
	if e = s.store.DeleteRule(id); e != nil {
		writeError(w, 500, e)
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}
func (s *Server) handleActivateRule(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	var req struct {
		Code        string `json:"code"`
		Enabled     bool   `json:"enabled"`
		RuleID      *int64 `json:"ruleId"`
		RuleVersion int    `json:"ruleVersion"`
	}
	if e := decodeJSON(r, &req); e != nil {
		writeError(w, 400, e)
		return
	}
	if e := s.engine.SetInteractionRule(req.Code, req.Enabled); e != nil {
		writeError(w, 400, e)
		return
	}
	c := s.engine.Config()
	c.RuleEnabled = req.Enabled
	c.ActiveRuleID = nil
	c.ActiveRuleCode = ""
	if req.Enabled && req.RuleID != nil {
		c.ActiveRuleID = req.RuleID
		c.ActiveRuleCode = req.Code
		c.ActiveRuleVersion = req.RuleVersion
		if c.ActiveRuleVersion == 0 {
			c.ActiveRuleVersion = 1
		}
	}
	_ = s.engine.UpdateLiveConfig(c)
	writeJSON(w, 200, map[string]any{"ok": true, "status": s.engine.Status()})
}
func (s *Server) handleSpecies(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	c := s.engine.Config()
	writeJSON(w, 200, map[string]any{"species": c.Species, "counts": s.engine.SpeciesCounts(), "statistics": s.engine.SpeciesStatistics(), "traitDefinitions": c.TraitDefinitions})
}
func (s *Server) handleSpeciesStats(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	writeJSON(w, 200, map[string]any{"items": s.engine.SpeciesStatistics()})
}

func (s *Server) restoreActiveRule() {
	if s.store == nil {
		return
	}
	c := s.engine.Config()
	if !c.RuleEnabled {
		_ = s.engine.SetInteractionRule("", false)
		return
	}
	if c.ActiveRuleCode != "" {
		_ = s.engine.SetInteractionRule(c.ActiveRuleCode, true)
		return
	}
	if c.ActiveRuleID == nil {
		_ = s.engine.SetInteractionRule("", false)
		return
	}
	xs, e := s.store.ListRules()
	if e != nil {
		return
	}
	for _, x := range xs {
		if x.ID == *c.ActiveRuleID {
			if e = s.engine.SetInteractionRule(x.Code, true); e != nil {
				writeLogNoop(e)
			}
			return
		}
	}
	_ = s.engine.SetInteractionRule("", false)
}
func writeLogNoop(error) {}
