// The model-specific half of this package's types. Everything that is the same
// for every model, such as how a model is loaded and its per-call options,
// comes from @desert-ant-labs/core, so it is documented in one place.
import type { CallOptions, ModelLoadOptions } from "@desert-ant-labs/core";
export { DesertAnt, type LogLevel } from "@desert-ant-labs/core";

/** The rate the model works at. Audio at any other rate is resampled. */
export declare const SAMPLE_RATE: 22050;

/** One beat. Times are in seconds from the start of the audio. */
export interface Beat {
  time: number;
  /** Bar number, from 1. Bar 0 holds the pickup beats before the first downbeat. */
  bar: number;
  /** Position in the bar, from 1 (the downbeat), usually up to `beatsPerBar`. A bar can be shorter or longer where Groove realigns the bars after a missed or extra beat. */
  beat: number;
  /** Beat probability from the network, `0...1`. */
  strength: number;
  /** Whether this beat starts a bar. */
  isDownbeat: boolean;
}

/** A drum hit. */
export interface Hit {
  time: number;
  kind: "kick" | "snare" | "hihat";
  /** Hit probability from the network, `0...1`. */
  strength: number;
}

/** A stretch of the song between two changes in the music. Groove doesn't label sections as verse or chorus. */
export interface Section {
  start: number;
  end: number;
  /** Position in the song, from 0. */
  index: number;
  /** Sections that sound like the same part of the song share a group. Numbered by first appearance. */
  group: number;
  /** How much the music changes at the start of this section, `0...1`. The first section has strength 1. */
  strength: number;
  /** Mean overall energy over the section, `0...1`. */
  energy: number;
}

export type EnergyBand = "overall" | "low" | "mid" | "high";

/** Loudness curves measured from the audio, each scaled to `0...1` over the song. */
export interface Energy {
  /** Values per second in every curve. */
  fps: number;
  overall: number[];
  /** Below about 250 Hz: bass and kick. */
  low: number[];
  mid: number[];
  /** Above about 4 kHz: cymbals and brightness. */
  high: number[];
  /** The value at `time` seconds, interpolated between frames. */
  value(time: number, band?: EnergyBand): number;
}

/** Where a moment falls in the music. */
export interface Position {
  bar: number;
  /** Position in the bar, from 1. */
  beat: number;
  /** How far through the current beat, `0...1`. */
  phase: number;
}

/** The timeline of a song: its beats, bars, drum hits, sections and energy. */
export interface Song {
  duration: number;
  /** Beats per minute. */
  tempo: number;
  /** Beats in a bar. */
  beatsPerBar: number;
  beats: Beat[];
  /** Kick, snare and hi-hat hits, in order of time. */
  hits: Hit[];
  /** The song split where the music changes, covering the whole song. */
  sections: Section[];
  energy: Energy;
  /** The bar and beat that contain `time`, and how far through that beat `time` is. */
  position(time: number): Position;
}

export interface AnalyzeOptions extends CallOptions {
  /** The tempo in beats per minute. Groove halves or doubles the beats it finds to match the tempo. */
  tempo?: number;
  /** Beats in a bar, an integer from 2 to 16. Groove decodes bars of this length. A bar can be shorter or longer where Groove realigns the bars after a missed or extra beat. */
  beatsPerBar?: number;
}

/**
 * Finds the beats, bars, tempo, drum hits, sections and energy of a song, on device.
 *
 * ```ts
 * const groove = await Groove.load();
 * const song = await groove.analyze(samples, 44100);
 * song.position(12.5).phase;
 * ```
 */
export declare class Groove {
  /** Load the model, downloading and caching it on first use. */
  static load(options?: ModelLoadOptions): Promise<Groove>;
  /** Analyze mono `samples` at `sampleRate`. */
  analyze(samples: Float32Array | number[], sampleRate?: number, options?: AnalyzeOptions): Promise<Song>;
  /** Whether the model is usable with no network. */
  isDownloaded(): boolean;
  /** Wait for the license requests in flight. */
  flushLicenses(): Promise<boolean>;
  /** Release the model. */
  dispose(): void;
}
