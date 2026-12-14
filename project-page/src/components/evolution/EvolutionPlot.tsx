import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-basic-dist-min'
import type { Data, Layout, PlotMouseEvent, Shape } from 'plotly.js'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { EvolutionBundle, EvolutionPointSelection, EvolutionProgram } from './types'

const Plot = createPlotlyComponent(Plotly)
const COMPACT_GAP_SPAN: [number, number] = [0.03, 0.34]
const COMPACT_SOC_SPAN: [number, number] = [0.41, 0.95]
const NARROW_PHASE_LABELS: Record<string, string> = {
  random: 'Random sampling',
  elite: 'Elite',
  champion: 'Refine',
}
const WRAPPED_PHASE_LABELS: Record<string, string> = {
  elite: 'Elite search<br>+ restarts',
  champion: 'Champion<br>refinement',
}

type EvolutionPlotProps = {
  bundle: EvolutionBundle
  programs: EvolutionProgram[]
  selectedOrdinal: number | null
  hoveredOrdinal: number | null
  onHover: (selection: EvolutionPointSelection | null) => void
  onSelect: (selection: EvolutionPointSelection) => void
}

function mapLinear(value: number, domain: [number, number], span: [number, number]) {
  return span[0] + ((value - domain[0]) * (span[1] - span[0])) / (domain[1] - domain[0])
}

function pointOrdinal(event: Readonly<PlotMouseEvent>) {
  const point = event.points[0]
  const custom = point?.customdata
  return typeof custom === 'number' ? custom : Number(custom)
}

function markerTrace(
  programs: EvolutionProgram[],
  y: (program: EvolutionProgram) => number | null,
  family: { id: string; label: string; color: string },
  size: number,
  opacity: number,
  showLegend: boolean,
): Data {
  const points = programs.filter((program) => program.family === family.id && y(program) !== null)
  return {
    type: 'scatter',
    mode: 'markers',
    x: points.map((program) => program.ordinal),
    y: points.map((program) => y(program) as number),
    customdata: points.map((program) => program.ordinal),
    hoverinfo: 'none',
    marker: {
      size,
      color: family.color,
      opacity,
      line: { color: '#FFFFFF', width: 0.8 },
    },
    name: family.label,
    legendgroup: family.id,
    showlegend: showLegend,
  }
}

function activeStep(programs: EvolutionProgram[], maxOrdinal: number) {
  const x = [0.5]
  const y = [0]
  let active = 0
  for (const program of programs.filter((item) => item.promotion && item.ordinal <= maxOrdinal)) {
    x.push(program.ordinal, program.ordinal)
    y.push(active, program.promotion?.cumulativeReduction ?? active)
    active = program.promotion?.cumulativeReduction ?? active
  }
  x.push(maxOrdinal + 0.5)
  y.push(active)
  return { x, y }
}

function trajectoryTraces(
  bundle: EvolutionBundle,
  programs: EvolutionProgram[],
  allPrograms: EvolutionProgram[],
): Data[] {
  const nonPromotedFinetuned = programs.filter(
    (program) => program.metrics.localSocReduction !== null && !program.flags.promoted,
  )
  const traces: Data[] = []

  for (const family of bundle.families) {
    const stems = nonPromotedFinetuned.filter((program) => program.family === family.id)
    traces.push({
      type: 'scatter',
      mode: 'lines',
      x: stems.flatMap((program) => [program.ordinal, program.ordinal, null]),
      y: stems.flatMap((program) => [
        mapLinear(program.metrics.activeCheckpointReduction, bundle.chart.socDomain, bundle.chart.socSpan),
        mapLinear(program.metrics.projectedCumulativeReduction ?? 0, bundle.chart.socDomain, bundle.chart.socSpan),
        null,
      ]),
      line: { color: family.color, width: 1 },
      opacity: 0.32,
      hoverinfo: 'skip',
      showlegend: false,
    })
    traces.push(
      markerTrace(
        programs.filter((program) => (program.metrics.adversarialGap ?? 0) > 0),
        (program) =>
          program.metrics.adversarialGap === null
            ? null
            : mapLinear(program.metrics.adversarialGap, bundle.chart.gapDomain, bundle.chart.gapSpan),
        family,
        7,
        0.82,
        false,
      ),
    )
    traces.push(
      markerTrace(
        nonPromotedFinetuned,
        (program) =>
          program.metrics.projectedCumulativeReduction === null
            ? null
            : mapLinear(program.metrics.projectedCumulativeReduction, bundle.chart.socDomain, bundle.chart.socSpan),
        family,
        8.5,
        0.88,
        true,
      ),
    )
  }

  const step = activeStep(allPrograms, bundle.displayMaxOrdinal)
  const stepY = step.y.map((value) => mapLinear(value, bundle.chart.socDomain, bundle.chart.socSpan))
  traces.push(
    {
      type: 'scatter',
      mode: 'lines',
      x: step.x,
      y: stepY,
      line: { color: bundle.style.checkpointCore, width: 6, shape: 'hv' },
      hoverinfo: 'skip',
      showlegend: false,
    },
    {
      type: 'scatter',
      mode: 'lines',
      x: step.x,
      y: stepY,
      line: { color: bundle.style.checkpointHighlight, width: 2, shape: 'hv' },
      hoverinfo: 'skip',
      showlegend: false,
    },
  )

  const promotions = programs.filter((program) => program.promotion)
  traces.push({
    type: 'scatter',
    mode: 'markers',
    x: promotions.map((program) => program.ordinal),
    y: promotions.map((program) =>
      mapLinear(program.promotion?.cumulativeReduction ?? 0, bundle.chart.socDomain, bundle.chart.socSpan),
    ),
    customdata: promotions.map((program) => program.ordinal),
    hoverinfo: 'none',
    marker: {
      symbol: 'star',
      size: promotions.map((program) => (program.ordinal === 81 ? 17 : 15)),
      color: bundle.style.checkpointCore,
      line: { color: '#FFFFFF', width: 1.4 },
    },
    name: 'Accepted policy update',
    showlegend: false,
  })

  return traces
}

function trajectoryShapes(bundle: EvolutionBundle): Partial<Shape>[] {
  const panelBoundary = (bundle.chart.gapSpan[1] + bundle.chart.socSpan[0]) / 2
  const shapes: Partial<Shape>[] = [
    { type: 'rect', x0: 0.5, x1: 83.5, y0: 0, y1: panelBoundary, fillcolor: bundle.style.gapBackground, line: { width: 0 }, layer: 'below' },
    { type: 'rect', x0: 0.5, x1: 83.5, y0: panelBoundary, y1: 1, fillcolor: bundle.style.axesBackground, line: { width: 0 }, layer: 'below' },
  ]
  for (const phase of bundle.phases) {
    if (phase.shade > 0) {
      shapes.push({
        type: 'rect', x0: phase.start, x1: phase.end, y0: 0, y1: 1,
        fillcolor: `rgba(125,135,144,${phase.shade})`, line: { width: 0 }, layer: 'below',
      })
    }
  }
  for (const x of [1, 10, 20, 30, 40, 50, 60, 70, 80]) {
    shapes.push({ type: 'line', x0: x, x1: x, y0: 0, y1: 1, line: { color: bundle.style.grid, width: 0.7 }, layer: 'below' })
  }
  for (const value of Array.from({ length: 11 }, (_, index) => index * 0.15)) {
    const y = mapLinear(value, bundle.chart.gapDomain, bundle.chart.gapSpan)
    shapes.push({ type: 'line', x0: 0.5, x1: 83.5, y0: y, y1: y, line: { color: bundle.style.grid, width: 0.5 }, layer: 'below' })
  }
  for (const value of Array.from({ length: 11 }, (_, index) => index * 2.5)) {
    const y = mapLinear(value, bundle.chart.socDomain, bundle.chart.socSpan)
    shapes.push({ type: 'line', x0: 0.5, x1: 83.5, y0: y, y1: y, line: { color: bundle.style.grid, width: 0.5 }, layer: 'below' })
  }
  shapes.push(
    { type: 'line', x0: 0.5, x1: 83.5, y0: panelBoundary, y1: panelBoundary, line: { color: bundle.style.separator, width: 1.6 } },
    {
      type: 'line', x0: 0.5, x1: 83.5,
      y0: mapLinear(bundle.chart.gapGate, bundle.chart.gapDomain, bundle.chart.gapSpan),
      y1: mapLinear(bundle.chart.gapGate, bundle.chart.gapDomain, bundle.chart.gapSpan),
      line: { color: bundle.style.text, width: 1, dash: 'dash' },
    },
  )
  for (const x of [55.5, 69.5]) {
    shapes.push({ type: 'line', x0: x, x1: x, y0: 0, y1: 1, line: { color: bundle.style.policyShade, width: 1, dash: 'dot' } })
  }
  for (const program of bundle.programs.filter((candidate) => candidate.promotion)) {
    shapes.push({
      type: 'line', x0: program.ordinal, x1: program.ordinal, y0: 0, y1: 1,
      line: { color: bundle.style.checkpointCore, width: 0.7 }, opacity: 0.18,
    })
  }
  return shapes
}

function emphasisTrace(
  bundle: EvolutionBundle,
  program: EvolutionProgram | undefined,
  color: string,
  size: number,
): Data {
  if (!program) return { type: 'scatter', mode: 'markers', x: [], y: [], showlegend: false, hoverinfo: 'skip' }
  const points: Array<[number, number]> = []
  if (program.metrics.adversarialGap !== null && program.metrics.adversarialGap > 0) {
    points.push([program.ordinal, mapLinear(program.metrics.adversarialGap, bundle.chart.gapDomain, bundle.chart.gapSpan)])
  }
  const soc = program.flags.promoted ? program.promotion?.cumulativeReduction : program.metrics.projectedCumulativeReduction
  if (soc !== null && soc !== undefined) points.push([program.ordinal, mapLinear(soc, bundle.chart.socDomain, bundle.chart.socSpan)])
  return {
    type: 'scatter', mode: 'markers', x: points.map(([x]) => x), y: points.map(([, y]) => y),
    marker: { symbol: 'circle-open', size, color, line: { color, width: 4 } },
    hoverinfo: 'skip', showlegend: false,
  }
}

function pointSelection(event: Readonly<PlotMouseEvent>): EvolutionPointSelection {
  const pointer = (event as PlotMouseEvent & { event?: MouseEvent }).event
  return {
    ordinal: pointOrdinal(event),
    clientX: pointer?.clientX ?? 0,
    clientY: pointer?.clientY ?? 0,
  }
}

function roundPlotArea(graphDiv: HTMLElement) {
  const background = graphDiv.querySelector<SVGRectElement>('.plotly .bg')
  background?.setAttribute('rx', '18')
  background?.setAttribute('ry', '18')
  graphDiv.querySelectorAll<SVGRectElement>('.plotclip rect').forEach((rect) => {
    rect.setAttribute('rx', '18')
    rect.setAttribute('ry', '18')
  })
  graphDiv.querySelectorAll<SVGRectElement>('.axesclip[id$="xy"] rect').forEach((rect) => {
    rect.setAttribute('rx', '18')
    rect.setAttribute('ry', '18')
  })
  const svg = graphDiv.querySelector<SVGSVGElement>('.main-svg')
  if (!background || !svg) return
  let outline = svg.querySelector<SVGRectElement>('.evolution-plot-outline')
  if (!outline) {
    outline = document.createElementNS('http://www.w3.org/2000/svg', 'rect')
    outline.classList.add('evolution-plot-outline')
  }
  for (const attribute of ['x', 'y', 'width', 'height']) {
    const value = background.getAttribute(attribute)
    if (value) outline.setAttribute(attribute, value)
  }
  outline.setAttribute('rx', '18')
  outline.setAttribute('ry', '18')
  svg.appendChild(outline)
}

export function EvolutionPlot({ bundle, programs, selectedOrdinal, hoveredOrdinal, onHover, onSelect }: EvolutionPlotProps) {
  const plotHost = useRef<HTMLDivElement>(null)
  const [plotSize, setPlotSize] = useState({ width: 0, height: 0 })
  const { width: plotWidth, height: plotHeight } = plotSize
  const displayBundle = useMemo<EvolutionBundle>(() => ({
    ...bundle,
    chart: {
      ...bundle.chart,
      gapSpan: COMPACT_GAP_SPAN,
      socSpan: COMPACT_SOC_SPAN,
    },
  }), [bundle])

  useEffect(() => {
    const host = plotHost.current
    if (!host) return
    const measure = () => {
      const { clientWidth: width, clientHeight: height } = host
      if (!width || !height) return
      setPlotSize((current) => current.width === width && current.height === height ? current : { width, height })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(host)
    return () => observer.disconnect()
  }, [])

  const baseTraces = useMemo(
    () => trajectoryTraces(displayBundle, programs, bundle.programs),
    [bundle.programs, displayBundle, programs],
  )

  const hoveredTrace = useMemo(
    () => emphasisTrace(displayBundle, programs.find((program) => program.ordinal === hoveredOrdinal), '#00A6B8', 20),
    [displayBundle, hoveredOrdinal, programs],
  )
  const selectedTrace = useMemo(
    () => emphasisTrace(displayBundle, programs.find((program) => program.ordinal === selectedOrdinal), displayBundle.style.checkpointCore, 24),
    [displayBundle, programs, selectedOrdinal],
  )
  const traces = useMemo(() => [...baseTraces, hoveredTrace, selectedTrace], [baseTraces, hoveredTrace, selectedTrace])

  const layout = useMemo<Partial<Layout>>(() => {
    const narrow = plotWidth < 480
    const short = plotHeight < 330
    const gapTicks = short ? [0, 0.3, 0.9, 1.5] : [0, 0.3, 0.6, 0.9, 1.2, 1.5]
    const socTicks = short ? [0, 10, 20] : [0, 5, 10, 15, 20, 25]
    const programTicks = narrow ? [1, 20, 40, 60, 80] : [1, 10, 20, 30, 40, 50, 60, 70, 80]
    const margin = { l: narrow ? 51 : 62, r: narrow ? 10 : 16, t: 8, b: 36 }
    const axisTitleX = (13 - margin.l) / Math.max(1, plotWidth - margin.l - margin.r)
    const gapLabelY = (displayBundle.chart.gapSpan[0] + displayBundle.chart.gapSpan[1]) / 2
    const socLabelY = (displayBundle.chart.socSpan[0] + displayBundle.chart.socSpan[1]) / 2
    const phaseLabels = narrow ? NARROW_PHASE_LABELS : plotWidth < 940 ? WRAPPED_PHASE_LABELS : {}
    return {
      autosize: false,
      width: plotWidth,
      height: plotHeight,
      margin,
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: displayBundle.style.axesBackground,
      font: { family: 'JetBrains Mono Local, monospace', color: displayBundle.style.text, size: 11 },
      showlegend: false,
      hovermode: 'closest',
      uirevision: 'evolution-trajectory',
      xaxis: {
        range: [0.5, 83.5],
        tickvals: programTicks,
        tickfont: { size: 11 },
        title: { text: 'Generator program', font: { size: 11 }, standoff: 4 },
        fixedrange: true, showgrid: false, zeroline: false,
      },
      yaxis: {
        range: [0, 1], fixedrange: true, showgrid: false, zeroline: false,
        tickfont: { size: 11 },
        tickvals: [
          ...gapTicks.map((value) => mapLinear(value, displayBundle.chart.gapDomain, displayBundle.chart.gapSpan)),
          ...socTicks.map((value) => mapLinear(value, displayBundle.chart.socDomain, displayBundle.chart.socSpan)),
        ],
        ticktext: [...gapTicks.map((value) => value.toFixed(1)), ...socTicks.map(String)],
      },
      shapes: trajectoryShapes(displayBundle),
      annotations: [
        ...displayBundle.phases.map((phase) => ({
          x: (phase.start + phase.end) / 2, y: 0.992, text: phaseLabels[phase.id] ?? phase.label, showarrow: false,
          xanchor: 'center' as const, yanchor: 'top' as const,
          font: { family: 'JetBrains Mono Local, monospace', size: narrow ? 10 : 11, color: displayBundle.style.muted },
        })),
        {
          xref: 'paper', yref: 'paper', x: axisTitleX, y: gapLabelY,
          xanchor: 'center', yanchor: 'middle',
          text: short ? '<b>Expert gap</b>' : '<b>Expert–policy gap</b>',
          textangle: -90,
          showarrow: false, font: { size: 11, color: displayBundle.style.text },
        },
        {
          xref: 'paper', yref: 'paper', x: axisTitleX, y: socLabelY,
          xanchor: 'center', yanchor: 'middle',
          text: short ? '<b>SoC reduction, %</b>' : '<b>Validation SoC reduction, %</b>',
          textangle: -90,
          showarrow: false, font: { size: 11, color: displayBundle.style.text },
        },
      ],
    }
  }, [displayBundle, plotHeight, plotWidth])

  if (programs.length === 0) return null
  return (
    <div className="evolution-plot-host" ref={plotHost}>
      {plotWidth > 0 && plotHeight > 0 && (
        <Plot
          data={traces}
          layout={layout}
          config={{ displayModeBar: false, displaylogo: false, scrollZoom: false, doubleClick: false }}
          className="evolution-plot"
          style={{ display: 'block' }}
          onInitialized={(_, graphDiv) => roundPlotArea(graphDiv)}
          onUpdate={(_, graphDiv) => roundPlotArea(graphDiv)}
          onHover={(event) => onHover(pointSelection(event))}
          onUnhover={() => onHover(null)}
          onClick={(event) => {
            const selection = pointSelection(event)
            if (Number.isInteger(selection.ordinal)) onSelect(selection)
          }}
        />
      )}
    </div>
  )
}
