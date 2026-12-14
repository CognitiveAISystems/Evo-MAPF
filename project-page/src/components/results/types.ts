export type ResultMarker = 'diamond' | 'plus' | 'x' | 'triangle-down' | 'circle' | 'star'

export type ResultMethod = {
  id: string
  label: string
  color: string
  highlight?: string
  band?: string
  marker: ResultMarker
}

export type ResultMetric = {
  value: number
  low: number | null
  high: number | null
}

export type ResultPoint = {
  agentCount: number
  scenarioCount: number
  success: ResultMetric & { successCount: number }
  relativeSoc: (ResultMetric & { jointSuccessCount: number }) | null
  collisions: (ResultMetric & { episodeCount: number }) | null
}

export type ResultSeries = {
  methodId: string
  points: ResultPoint[]
}

export type ResultMethodAvailability = {
  methodId: string
  status: 'unavailable'
  reasonCode: string
  reason: string
}

export type ResultFamily = {
  id: string
  label: string
  agentCounts: number[]
  relativeSocDomain: [number, number]
  collisionDomain: [number, number]
  mapPreview: {
    src: string
    width: number
    height: number
    obstacleCount: number
  }
  methodAvailability: ResultMethodAvailability[]
  series: ResultSeries[]
}

export type ResultsBundle = {
  version: string
  source: string
  protocol: {
    familyCount: number
    settingCount: number
    scenariosPerSetting: number
    completeMethodScenarioCount: number
    relativeSocMinimumJointSuccesses: number
    successInterval: string
    relativeSocInterval: string
    collisionInterval: string
    collisionMetric: string
  }
  style: {
    axesBackground: string
    grid: string
    border: string
    text: string
  }
  methods: ResultMethod[]
  families: ResultFamily[]
}

export type ResultMetricKey = 'success' | 'relativeSoc' | 'collisions'

export type ResultHover = {
  familyId: string
  methodId: string
  metric: ResultMetricKey
  point: ResultPoint
  x: number
  y: number
}
