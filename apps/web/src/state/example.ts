import csv from '../assets/retail_loyalty.csv?raw';
import { uid } from '../util/id';
import { DEFAULT_IMPORT } from './store';
import type { IndicatorSide, Project, UIConstruct } from './types';

/** Example project shown on first start (synthetic retail survey, n = 300, missing values coded -99). */
export function exampleProject(): Project {
  const now = new Date().toISOString();
  const dsId = uid('ds');
  const c = (name: string, mode: 'A' | 'B', indicators: string[], x: number, y: number, side: IndicatorSide): UIConstruct => ({
    id: uid('c'),
    name,
    mode,
    indicators,
    x,
    y,
    side,
    notes: '',
  });
  const constructs = [
    c('SERV', 'B', ['serv_1', 'serv_2', 'serv_3', 'serv_4', 'serv_5'], 170, 60, 'left'),
    c('PRICE', 'B', ['price_1', 'price_2', 'price_3', 'price_4'], 170, 470, 'left'),
    c('IMAGE', 'B', ['img_1', 'img_2', 'img_3'], 170, 270, 'left'),
    c('TRUST', 'A', ['trust_1', 'trust_2', 'trust_3', 'trust_4'], 470, 120, 'top'),
    c('SAT', 'A', ['sat_1', 'sat_2', 'sat_3'], 470, 330, 'bottom'),
    c('VAL', 'A', ['val_1'], 820, 480, 'bottom'),
    c('LOY', 'A', ['loy_1', 'loy_2', 'loy_3'], 850, 250, 'right'),
  ];
  const id = (n: string) => constructs.find((x) => x.name === n)!.id;
  const links: [string, string][] = [
    ['SERV', 'TRUST'],
    ['IMAGE', 'TRUST'],
    ['SERV', 'SAT'],
    ['PRICE', 'SAT'],
    ['TRUST', 'SAT'],
    ['PRICE', 'VAL'],
    ['SAT', 'VAL'],
    ['TRUST', 'LOY'],
    ['SAT', 'LOY'],
    ['VAL', 'LOY'],
  ];
  return {
    id: uid('prj'),
    name: 'Example: retail loyalty',
    createdAt: now,
    datasets: [
      {
        id: dsId,
        name: 'retail_loyalty',
        fileName: 'retail_loyalty.csv',
        source: { kind: 'text', text: csv },
        settings: { ...DEFAULT_IMPORT, missingMarker: '-99' },
        scale: {},
        groups: [
          { id: uid('grp'), name: 'group = 1', kind: 'variable', column: 'group', value: 1 },
          { id: uid('grp'), name: 'group = 2', kind: 'variable', column: 'group', value: 2 },
        ],
        createdAt: now,
      },
    ],
    models: [
      {
        id: uid('mdl'),
        name: 'Retail loyalty model',
        datasetId: dsId,
        constructs,
        paths: links.map(([a, b]) => ({ id: uid('p'), from: id(a), to: id(b) })),
        notes: [{ id: uid('n'), x: 720, y: 20, text: 'SERV, PRICE and IMAGE are formative (Mode B);\nthe other constructs are reflective (Mode A).' }],
        version: 1,
        createdAt: now,
      },
    ],
    reportIds: [],
  };
}
