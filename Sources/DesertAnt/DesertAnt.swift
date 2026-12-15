// The one import a model SDK needs. The core is small single-purpose modules,
// each with its own tests and per-platform backends; this re-exports the common
// surface so adding a capability does not mean editing every SDK's manifest.
// Optional capabilities such as AudioIO and AudioDSP stay separate and are
// dependencies only of models that use them.
//
// Two layers. `DesertAntBase` is what every model loads: licensing, the API
// key, the install and device ids, logging, and the cross-language harness.
// This module adds the layer for models that fetch files and run on an
// inference runtime.

// The base core.
@_exported import DesertAntBase

// Text primitives.
@_exported import Regex
@_exported import TextNormalization

// Models: the catalog's declarations, the verified store behind them (models
// are downloaded on demand, never bundled as package resources), and the
// platform's inference sessions.
@_exported import ModelCatalog
@_exported import ModelStore
@_exported import Inference
