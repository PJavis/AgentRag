import remarkGfm, { type Options } from 'remark-gfm'

/** Tables, task lists and ~~struck out~~ text. A single "~" stays: in "25~50 mg, 2~3 lần" it means "to". */
export const gfm: [typeof remarkGfm, Options] = [remarkGfm, { singleTilde: false }]
