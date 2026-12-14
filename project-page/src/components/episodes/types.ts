export type EpisodeRole = 'held-out-test' | 'evolved-training'

export type EpisodeIndexItem = {
  id: string
  role: EpisodeRole
  familyId: string
  label: string
  description: string
  width: number
  height: number
  agentCount: number
  scenarioIndex: number | null
  scenarioLabel: string
  horizon: number
  tracePath: string
  fallbackPoster: string
  fallbackVideo: string
  compressedBytes: number
  sha256: string
}

export type EpisodeIndex = {
  schemaVersion: number
  episodeCount: number
  provenance?: {
    manifestSha256: string
    checkpoints: Record<string, string>
    evaluatorVersion: string
  }
  episodes: EpisodeIndexItem[]
}

export type EpisodeSummary = {
  status: string
  success: boolean
  failureReason: string | null
  individualSuccessRate: number
  soc: number
  rejectedConflicts: number
  executedSteps: number
  wallTimeout: boolean
  horizonExhausted: boolean
}

export type EpisodePolicy = {
  id: string
  label: string
  evaluatorVersion?: string
  checkpointSha256: string
  positions: Array<Array<[number, number]>>
  actions: number[][]
  timeline: {
    atGoal: number[]
    socAccrued: number[]
    rejectedConflicts: number[]
    rejectedEvents: Array<[number, number[]]>
  }
  summary: EpisodeSummary
}

export type EpisodeTrace = {
  schemaVersion: number
  id: string
  scenario: {
    id: string
    sha256: string
    role: EpisodeRole
    familyId: string
    label: string
    description: string
    width: number
    height: number
    agentCount: number
    scenarioIndex: number | null
    scenarioSeed: number
    mapSeed: number | null
    policySeed: string
    horizon: number
    suiteVersion: string
    sourceScenarioSha256: string | null
    mapSha256: string | null
    environment: {
      movement: string
      collision_system: string
      on_target: string
      observation_type?: string
      obs_radius?: number
    }
    graph: string[]
    starts: Array<[number, number]>
    goals: Array<[number, number]>
  }
  policies: {
    base: EpisodePolicy
    evolved: EpisodePolicy
  }
}
