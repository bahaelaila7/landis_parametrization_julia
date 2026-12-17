//! The SoA engines' run (Biomass Succession, PnET): src/scenario.jl `run_scenario` for the plugins biomass and pnet. The run is shared; a plugin is
//! what implements [`SoaPlugin`] (biomass.rs, pnet.rs). Under construction: the trait is fixed, the run comes next.
//!
//! # The plugin interface
//! The run owns the plots, the plan, the management, the metrics and the harvest generators; a plugin owns its sites (Julia's `SiteSoA` of one
//! plugin: per site scalars and per cohort arrays) and their yearly step. Conventions, as in the Julia:
//! - sites `i` are 0-based, in the order of [`SiteInit`]s given to `new` (Julia's `plot_id` order); one site per scenario plot;
//! - cohorts `k` are 0-based (Julia `1:site.live`), their order is the plugin's and must be Julia's: removal is Julia's swap-remove
//!   (`_remove_cohort!`: the last cohort moves into slot k), adding appends;
//! - `esp` is the cohort's eco-local species index, 1-based as Julia's `c_species` (`ps.params.ECO_SPECIES_IDS[eco][esp]` = global species);
//! - numbers cross the trait as f64; a plugin that keeps Float32 (Julia `FloatType`) rounds on the way in (`as f32`) exactly where Julia converts.
pub use crate::data::State;
use crate::params::ParamSet;
use serde_json::Value;

/// One site at the start (Julia `make_sites`' rows of one plot id, plus the plot's meta that plugins read).
#[derive(Clone, Debug)]
pub struct SiteInit {
    /// eco cell, 1-based (Julia `eco_id`)
    pub eco: usize,
    /// the scenario plot's id (Julia `plot_id` = `mapcode`), 1-based
    pub plot_id: usize,
    /// the request's cn (map stand "stand:<id>", or the FIA PLOT.CN)
    pub cn: String,
    /// natural key STATE_UNIT_COUNTY_PLOT of an inventory plot ("" for a map stand)
    pub key: String,
    pub l4: String, pub l3: String,
    /// published coordinates (NaN where unknown)
    pub lat: f64, pub lon: f64,
    /// the year of the start (Julia `Dates.year(measdate)`); elapsed year t of `step` is calendar year `year0 + t`
    pub year0: i64,
    /// FIA site class 1..7 (0 unknown)
    pub siteclcd: i64,
    /// soil [porosity, field capacity, wilting point, rooting depth mm] where known (request's `soil`, else the plot table's)
    pub soil: Option<[f64; 4]>,
    /// initial cohorts (esp, age, agb g/m²) in the order `add_cohort!` takes them in `_make_sites` (sorted by age descending, then esp, then agb,
    /// as the run gives them), values already as Julia's `FloatType` columns hold them (f32 widened)
    pub cohorts: Vec<(usize, f64, f64)>,
}

/// What a plugin may read to build its run (Julia: `PluginConfig(pc)`, `generate_eco_params(pc, p)`, `make_ctx`, the site attributes).
pub struct RunCtx<'a> {
    pub st: &'a State,
    pub ps: &'a ParamSet,
    /// the request's `climate` (None: the default, src/scenario.jl DEFAULT_CLIMATE)
    pub climate: Option<&'a Value>,
    /// cycles × period years
    pub horizon: i64,
    pub seed: i64,
    pub establishment: bool,
}

/// A succession plugin's sites and step. Every site's random draws come from its own generator `Rng::keyed(&[seed, plot_id, "site"])`
/// (Julia: the sites reseeded by that key right after `make_sites` in `run_scenario`); `Rng::f32` is `rand(rng, FloatType)`, `Rng::range` is `rand(rng, a:b)`. (Julia: the plugin's `process_plugin!` over a `SiteSoA`, plus `add_cohort!` / `set_cohort_bio!`).
pub trait SoaPlugin: Sized {
    /// Julia `make_sites(...; spinup=false)` with the plugin's own init (BS: `BSTables`; PnET: `_pnet_context` + `_pnet_site_attrs`).
    /// Warnings word for word as the Julia pushes them.
    fn new(cx: &RunCtx, sites: &[SiteInit], warnings: &mut Vec<String>) -> Result<Self, String>;
    /// Julia `step!(SP, soa, t, ctx)`: every site one year, in site order; `t` = elapsed years 1..=horizon.
    fn step(&mut self, t: i64) -> Result<(), String>;
    fn n_sites(&self) -> usize;
    /// eco cell of site i (1-based)
    fn eco(&self, i: usize) -> usize;
    /// Julia `site.live`
    fn live(&self, i: usize) -> usize;
    /// cohort k of site i: (esp 1-based, age, biomass g/m²) (Julia `c_species`, `c_age`, `c_bio`)
    fn cohort(&self, i: usize, k: usize) -> (usize, f64, f64);
    /// Julia `_remove_cohort!` (swap-remove; `site.old = min(site.old, site.live)` where the plugin has it)
    fn remove(&mut self, i: usize, k: usize);
    /// Julia `set_cohort_bio!(pc, site, k, FloatType(bio))`
    fn set_bio(&mut self, i: usize, k: usize, bio: f64);
    /// Julia `add_cohort!(pc, site, UIntType(esp), FloatType(age), FloatType(bio))`
    fn add(&mut self, i: usize, esp: usize, age: f64, bio: f64);
    /// after a removal (Julia `_apply_removal!`'s last loop): the site's totals again (BS: `site.B = sum(c_bio)`)
    fn refresh(&mut self, i: usize);
}

/// `simulate` with a biomass or pnet set (Julia `run_scenario`, not HBAD4P)
pub fn run(_: &State, _: &ParamSet, _: &Value) -> Result<crate::types::RunOut, String> { Err("this engine is not translated yet".into()) }
