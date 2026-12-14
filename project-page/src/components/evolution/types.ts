export type EvolutionPointSelection = {
  ordinal: number
  clientX: number
  clientY: number
}

export type EvolutionProgram = {
  ordinal: number
  programId: string
  programShort: string
  codeId: string | null
  parentId: string | null
  parentOrdinal: number | null
  rootId: string | null
  rootStrategy: string
  family: string
  familyLabel: string
  familyColor: string
  phase: string
  mutationMode: string
  stage: string
  iterationFound: number | null
  flags: {
    valid: boolean
    connected: boolean
    expertSolved: boolean
    gapPassed: boolean
    finetuned: boolean
    positive: boolean
    promoted: boolean
  }
  metrics: {
    connectivity: number | null
    expertCsr: number | null
    expertIsr: number | null
    expertSoc: number | null
    policyCsr: number | null
    policyIsr: number | null
    policySoc: number | null
    adversarialGap: number | null
    activeCheckpointReduction: number
    localSocReduction: number | null
    projectedCumulativeReduction: number | null
  }
  promotion: {
    number: number
    verifiedSocBefore: number
    verifiedSocAfter: number
    localReduction: number
    cumulativeReduction: number
  } | null
  maps: Array<{ seed: number; src: string }>
  detailPath: string
}

export type EvolutionBundle = {
  schemaVersion: number
  displayMaxOrdinal: number
  summary: {
    programs: number
    gapScores: number
    gapPassed: number
    finetuned: number
    positive: number
    promoted: number
    finalCumulativeReduction: number
  }
  style: {
    fontFamily: string
    axesBackground: string
    gapBackground: string
    grid: string
    border: string
    text: string
    muted: string
    separator: string
    checkpointCore: string
    checkpointHighlight: string
    policyShade: string
    familyColors: Record<string, string>
  }
  chart: {
    gapGate: number
    gapDomain: [number, number]
    socDomain: [number, number]
    gapSpan: [number, number]
    socSpan: [number, number]
  }
  phases: Array<{ id: string; label: string; start: number; end: number; shade: number }>
  families: Array<{ id: string; label: string; color: string }>
  events: Array<Record<string, string>>
  programs: EvolutionProgram[]
}

export type ProgramDetail = {
  code: string
  parentDiff: string | null
  reflections: {
    agent_outputs?: {
      llm_insights?: { insights?: Array<Record<string, string>> }
      lineage_insights?: { insights?: Array<Record<string, string>> }
    }
  } | null
}
