import { NCA_DISPLAY_LABEL, type NcaDisplay } from '@latentis/engine';
import type { CalcSettings } from '../state/types';
import { Num, Radio } from './fields';

type Patch<T> = (p: Partial<T>) => void;

function SeedField({ name, seedMode, seed, onChange, hint }: { name: string; seedMode: 'fixed' | 'random'; seed: number; onChange: (p: { seedMode?: 'fixed' | 'random'; seed?: number }) => void; hint?: string }) {
  return (
    <div className="field">
      <label>Random number generator</label>
      <div className="col" style={{ gap: 6 }}>
        <Radio
          name={name}
          value={seedMode}
          onChange={(v) => onChange({ seedMode: v })}
          options={[
            ['fixed', 'Fixed seed (reproducible)'],
            ['random', 'Random seed'],
          ]}
        />
        {seedMode === 'fixed' && (
          <div className="row">
            <span className="muted">Seed</span>
            <Num value={seed} step={1} onChange={(v) => onChange({ seed: v })} />
          </div>
        )}
        {hint && <span className="hint">{hint}</span>}
      </div>
    </div>
  );
}

function ConstructSelect({ value, options, onChange }: { value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <select className="select" value={value} onChange={(e) => onChange(e.target.value)}>
      {options.length === 0 && <option value="">(no endogenous construct)</option>}
      {options.map((n) => (
        <option key={n} value={n}>
          {n}
        </option>
      ))}
    </select>
  );
}

const DISPLAYS = Object.entries(NCA_DISPLAY_LABEL) as [NcaDisplay, string][];

export function NcaTab({ value: v, onChange, endo }: { value: CalcSettings['nca']; onChange: Patch<CalcSettings['nca']>; endo: string[] }) {
  return (
    <div>
      <div className="field">
        <label>Outcome (target construct)</label>
        <ConstructSelect value={v.target} options={endo} onChange={(target) => onChange({ target })} />
      </div>
      <div className="field">
        <label>Conditions</label>
        <Radio
          name="ncaConditions"
          value={v.conditions}
          onChange={(conditions) => onChange({ conditions })}
          options={[
            ['all', 'All predecessors of the outcome (default)'],
            ['direct', 'Direct predecessors only'],
          ]}
        />
      </div>
      <div className="field">
        <label>Construct scores</label>
        <Radio
          name="ncaScores"
          value={v.scores}
          onChange={(scores) => onChange({ scores })}
          options={[
            ['unstandardized', 'Unstandardized latent variable scores (default)'],
            ['rescaled', 'Rescaled latent variable scores (0–100, as in IPMA)'],
          ]}
        />
      </div>
      <div className="field">
        <label>Ceiling lines</label>
        <span className="muted">CE-FDH (step function) and CR-FDH (regression line through the CE-FDH peers); empirical scope</span>
      </div>
      <div className="field">
        <label>Bottleneck steps</label>
        <Num value={v.steps} min={1} max={100} step={1} onChange={(steps) => onChange({ steps })} />
        <span className="hint">Number of outcome levels after the lowest one (default 10: 0, 10, …, 100 % of the range).</span>
      </div>
      <div className="field">
        <label>Outcome levels shown as</label>
        <select className="select" value={v.bottleneckY} onChange={(e) => onChange({ bottleneckY: e.target.value as NcaDisplay })}>
          {DISPLAYS.map(([k, l]) => (
            <option key={k} value={k}>
              {l}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Condition levels shown as</label>
        <select className="select" value={v.bottleneckX} onChange={(e) => onChange({ bottleneckX: e.target.value as NcaDisplay })}>
          {DISPLAYS.map(([k, l]) => (
            <option key={k} value={k}>
              {l}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label>Permutations</label>
        <Num value={v.permutations} min={0} step={1000} onChange={(permutations) => onChange({ permutations })} />
        <span className="hint">Permutation test of the effect sizes: the outcome scores are shuffled and d is recomputed (0 = no test).</span>
      </div>
      <div className="field">
        <label>Significance level</label>
        <Num value={v.alpha} min={0.001} max={0.49} step={0.01} onChange={(alpha) => onChange({ alpha })} />
      </div>
      {v.permutations > 0 && <SeedField name="ncaSeed" seedMode={v.seedMode} seed={v.seed} onChange={onChange} />}
      <p className="muted" style={{ fontSize: 12.5 }}>
        Necessary condition analysis (Dul 2016; Richter et al. 2020): a condition is necessary for the outcome when cases with a high outcome require at least a certain level of the
        condition. The effect size d = ceiling zone / scope; the bottleneck tables give the condition level required for each outcome level.
      </p>
    </div>
  );
}

export function CtaTab({ value: v, onChange }: { value: CalcSettings['cta']; onChange: Patch<CalcSettings['cta']> }) {
  return (
    <div>
      <div className="field">
        <label>Subsamples</label>
        <Num value={v.subsamples} min={10} step={1000} onChange={(subsamples) => onChange({ subsamples })} />
        <span className="hint">Bootstrap samples drawn with replacement; the same subsamples as bootstrapping with this seed.</span>
      </div>
      <div className="field">
        <label>Significance level</label>
        <Num value={v.alpha} min={0.001} max={0.49} step={0.01} onChange={(alpha) => onChange({ alpha })} />
        <span className="hint">Divided by the number of tetrads of each construct (Bonferroni).</span>
      </div>
      <div className="field">
        <label>Confidence intervals</label>
        <Radio
          name="ctaCi"
          value={v.ciMethod}
          onChange={(ciMethod) => onChange({ ciMethod })}
          options={[
            ['bc', 'Bias-corrected (default)'],
            ['percentile', 'Percentile'],
          ]}
        />
      </div>
      <SeedField name="ctaSeed" seedMode={v.seedMode} seed={v.seed} onChange={onChange} />
      <p className="muted" style={{ fontSize: 12.5 }}>
        Confirmatory tetrad analysis (Gudergan et al. 2008) tests the model-implied non-redundant vanishing tetrads of every construct with 4 to 25 indicators. If the adjusted interval
        of a tetrad excludes zero, a reflective measurement model is rejected for that construct.
      </p>
    </div>
  );
}

export function FimixTab({ value: v, onChange }: { value: CalcSettings['fimix']; onChange: Patch<CalcSettings['fimix']> }) {
  return (
    <div>
      <div className="field">
        <label>Number of segments</label>
        <Num value={v.segments} min={1} max={20} step={1} onChange={(segments) => onChange({ segments })} />
        <span className="hint">Run 1, 2, 3, … segments and compare the information criteria (e.g. AIC3, CAIC) and the entropy (EN).</span>
      </div>
      <div className="field">
        <label>Maximum number of iterations</label>
        <Num value={v.maxIterations} min={1} step={500} onChange={(maxIterations) => onChange({ maxIterations })} />
      </div>
      <div className="field">
        <label>Stop criterion (10^-X)</label>
        <Num value={v.stopExponent} min={1} max={15} step={1} onChange={(stopExponent) => onChange({ stopExponent })} />
        <span className="hint">The EM algorithm stops when the log-likelihood changes by less than 10^-X.</span>
      </div>
      <div className="field">
        <label>Number of repetitions</label>
        <Num value={v.repetitions} min={1} step={1} onChange={(repetitions) => onChange({ repetitions })} />
        <span className="hint">Runs from different random starting partitions; the one with the highest log-likelihood is kept.</span>
      </div>
      <div className="field">
        <label>Construct scores</label>
        <Radio
          name="fimixScores"
          value={v.scores}
          onChange={(scores) => onChange({ scores })}
          options={[
            ['unstandardized', 'Unstandardized latent variable scores (default)'],
            ['standardized', 'Standardized latent variable scores'],
          ]}
        />
      </div>
      <div className="field">
        <label>Intercepts</label>
        <label className="check">
          <input type="checkbox" checked={v.intercepts} onChange={(e) => onChange({ intercepts: e.target.checked })} /> Segment-specific intercepts in the structural regressions
        </label>
      </div>
      <SeedField name="fimixSeed" seedMode={v.seedMode} seed={v.seed} onChange={onChange} />
      <p className="muted" style={{ fontSize: 12.5 }}>
        Finite mixture PLS (Hahn et al. 2002; Sarstedt et al. 2011) estimates segment-specific structural models on the construct scores of the full-sample estimation and assigns
        each case a probability of membership in every segment.
      </p>
    </div>
  );
}

export function PosTab({
  value: v,
  onChange,
  endo,
  n,
  autoMinSize,
  variables,
}: {
  value: CalcSettings['pos'];
  onChange: Patch<CalcSettings['pos']>;
  endo: string[];
  /** Number of cases of the dataset. */
  n: number;
  /** Minimum segment size of the ten-times rule. */
  autoMinSize: number;
  /** Candidate pre-segmentation variables with their number of distinct values. */
  variables: { name: string; distinct: number }[];
}) {
  return (
    <div>
      <div className="field">
        <label>Number of segments</label>
        <Num value={v.segments} min={2} max={10} step={1} onChange={(segments) => onChange({ segments })} />
      </div>
      <div className="field">
        <label>Maximum number of iterations</label>
        <Num value={v.maxIterations} min={1} step={100} onChange={(maxIterations) => onChange({ maxIterations })} />
      </div>
      <div className="field">
        <label>Search depth</label>
        <Num value={v.searchDepth} min={0} step={10} onChange={(searchDepth) => onChange({ searchDepth })} />
        <span className="hint">Candidate cases tried per iteration (0 = number of cases, {n}).</span>
      </div>
      <div className="field">
        <label>Initial separation</label>
        <div className="col" style={{ gap: 6 }}>
          <Radio
            name="posStart"
            value={v.start}
            onChange={(start) => onChange({ start })}
            options={[
              ['random', 'Random (default)'],
              ['fimix', 'FIMIX-PLS (with the FIMIX-PLS settings of this model)'],
              ['variable', 'Pre-segmentation variable'],
            ]}
          />
          {v.start === 'variable' && (
            <select className="select" value={v.variable} onChange={(e) => onChange({ variable: e.target.value })}>
              <option value="">(select a variable)</option>
              {variables.map((x) => (
                <option key={x.name} value={x.name}>
                  {x.name} ({x.distinct} values)
                </option>
              ))}
            </select>
          )}
        </div>
      </div>
      <div className="field">
        <label>Optimization criterion</label>
        <div className="col" style={{ gap: 6 }}>
          <Radio
            name="posCriterion"
            value={v.criterion}
            onChange={(criterion) => onChange({ criterion })}
            options={[
              ['all', 'Sum of R² of all endogenous constructs (default)'],
              ['target', 'R² of a target construct'],
            ]}
          />
          {v.criterion === 'target' && <ConstructSelect value={v.target} options={endo} onChange={(target) => onChange({ target })} />}
        </div>
      </div>
      <div className="field">
        <label>Weighting</label>
        <label className="check">
          <input type="checkbox" checked={v.weighted} onChange={(e) => onChange({ weighted: e.target.checked })} /> Weight each segment’s R² by its relative size
        </label>
      </div>
      <div className="field">
        <label>Minimum segment size</label>
        <Num value={v.minSize} min={0} step={5} onChange={(minSize) => onChange({ minSize })} />
        <span className="hint">0 = automatic: {autoMinSize} cases (ten times the largest number of arrows pointing at a construct).</span>
      </div>
      {v.start === 'random' && <SeedField name="posSeed" seedMode={v.seedMode} seed={v.seed} onChange={onChange} />}
      <p className="muted" style={{ fontSize: 12.5 }}>
        Prediction-oriented segmentation (Becker et al. 2013) reassigns cases between segments, each estimated with PLS-SEM, as long as the objective criterion improves.
      </p>
    </div>
  );
}
