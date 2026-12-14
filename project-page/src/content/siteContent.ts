import { publicUrl } from '../lib/publicUrl'

export type CoordinationFrame = {
  src: string
  alt: string
}

export type CoordinationStory = {
  id: string
  tabLabel: string
  title: string
  challenge: string
  expertSolution: string
  trainingSignal: string
  animatedSrc: string
  animationAlt: string
  animationCaption: string
  regionLegend: Array<'maneuver' | 'passage'>
  orderGuide?: {
    title: string
    axis: string
    startLabel: string
    start: string[]
    finalLabel: string
    final: string[]
    tones: Record<string, 'coral' | 'blue'>
    note: string
  }
  frames: CoordinationFrame[]
}

export type Author = {
  name: string
  scholarUrl: string
}

const asset = (path: string) => publicUrl(`assets/${path}`)

export const siteContent = {
  title: 'Learning Where to Learn',
  subtitle: 'Scenario Evolution for Multi-Agent Pathfinding',
  shortName: 'Evo-MAPF',
  authors: [
    {
      name: 'Artem Pshenitsyn',
      scholarUrl: 'https://scholar.google.com/citations?user=tGfUmsoAAAAJ&hl=en',
    },
    {
      name: 'Anton Andreychuk',
      scholarUrl: 'https://scholar.google.com/citations?user=xtcLdhcAAAAJ&hl=en',
    },
    {
      name: 'Konstantin Yakovlev',
      scholarUrl: 'https://scholar.google.com/citations?user=Tw0A27kAAAAJ&hl=en',
    },
    {
      name: 'Aleksandr Panov',
      scholarUrl: 'https://scholar.google.com/citations?user=6pijIbMAAAAJ&hl=en',
    },
    {
      name: 'Alexey Skrynnik',
      scholarUrl: 'https://scholar.google.com/citations?user=ITgs9IMAAAAJ&hl=en',
    },
  ] satisfies Author[],
  repository: 'https://github.com/CognitiveAISystems/Evo-MAPF',
  dataset: 'https://huggingface.co/datasets/Square596/Evo-MAPF',
  summary:
    'Evo-MAPF uses an LLM to evolve map generators. With 32-agent demonstrations, it improves coordination in teams of up to 512 agents without changing the policy architecture.',
  publication: {
    status: 'forthcoming',
    url: null as string | null,
  },
  references: {
    primal: {
      label: 'PRIMAL',
      href: 'https://arxiv.org/abs/1809.03531',
    },
    magat: {
      label: 'MAGAT',
      href: 'https://arxiv.org/abs/2011.13219',
    },
    dcc: {
      label: 'DCC',
      href: 'https://arxiv.org/abs/2109.05413',
    },
    scrimp: {
      label: 'SCRIMP',
      href: 'https://arxiv.org/abs/2303.00605',
    },
    mapfGpt: {
      label: 'MAPF-GPT',
      href: 'https://arxiv.org/abs/2409.00134',
    },
    mapfGptDdg: {
      label: 'MAPF-GPT-DDG',
      href: 'https://arxiv.org/abs/2506.23793',
    },
    lcMapf: {
      label: 'LC-MAPF',
      href: 'https://arxiv.org/abs/2605.07637',
    },
    lacam3: {
      label: 'LaCAM3',
      href: 'https://arxiv.org/abs/2308.04292',
    },
    magatPlus: {
      label: 'MAGAT+',
      href: 'https://arxiv.org/abs/2510.17382',
    },
    hMagat: {
      label: 'HMAGAT',
      href: 'https://arxiv.org/abs/2602.06733',
    },
    gigaEvo: {
      label: 'GigaEvo',
      href: 'https://arxiv.org/abs/2511.17592',
    },
    evoX: {
      label: 'EvoX',
      href: 'https://arxiv.org/abs/2602.23413',
    },
  },
  coordinationStories: [
    {
      id: 'rotate-together',
      tabLabel: 'Rotate together',
      title: 'A 4-agent rotation requires 1 joint decision.',
      challenge:
        'Every cell in the 2x2 block is occupied, so an isolated move would collide.',
      expertSolution:
        'The expert rotates all 4 agents simultaneously, vacating each cell as the next agent enters it.',
      trainingSignal:
        'Imitation learning records the 4 compatible actions as synchronized supervision.',
      animatedSrc: asset('interactions/v4/animated/compact-rotation.svg'),
      animationAlt:
        'Complete recorded expert trajectory around a 4-agent cyclic rotation, with synchronized actions highlighted.',
      animationCaption:
        'Arrows and wait rings show the recorded expert action at each step.',
      regionLegend: ['maneuver'],
      frames: [
        {
          src: asset('interactions/v4/story/compact-rotation-challenge.svg'),
          alt: '4 labeled agents occupying every cell of a 2x2 region in a recorded expert trajectory.',
        },
        {
          src: asset('interactions/v4/story/compact-rotation-solution.svg'),
          alt: '4 labeled agents with synchronized arrows forming a collision-free cyclic rotation.',
        },
        {
          src: asset('interactions/v4/story/compact-rotation-outcome.svg'),
          alt: 'The same 4 agents after completing the coordinated cyclic rotation.',
        },
      ],
    },
    {
      id: 'corridor-reorder',
      tabLabel: 'Reorder through bottlenecks',
      title: 'Open spaces let opposing flows change order before narrow passages.',
      challenge:
        'A single-lane passage prevents overtaking while opposing flows converge.',
      expertSolution:
        'The expert uses the open areas for coordinated waits and side-steps, changing the order before agents enter the passage.',
      trainingSignal:
        'These interdependent moves become supervised action targets, including waits and detours whose value depends on neighboring agents.',
      animatedSrc: asset('interactions/v4/animated/corridor-reorder.svg'),
      animationAlt:
        'Complete recorded expert trajectory showing 14 numbered agents from opposing flows entering a shared corridor and separating toward upper and lower exits.',
      animationCaption:
        'The same 14 agents stay numbered while their recorded actions update at each step.',
      regionLegend: ['maneuver', 'passage'],
      orderGuide: {
        title: 'Order through the shared passage',
        axis: 'Top to bottom',
        startLabel: 'Initial order',
        start: ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14'],
        finalLabel: 'After reordering',
        final: ['7', '14', '6', '13', '9', '10', '2', '1', '5', '3', '4', '11', '8', '12'],
        tones: {
          '1': 'coral', '2': 'coral', '3': 'coral', '4': 'coral', '5': 'coral', '6': 'blue',
          '7': 'blue', '8': 'coral', '9': 'blue', '10': 'coral', '11': 'coral', '12': 'coral',
          '13': 'blue', '14': 'blue',
        } as Record<string, 'coral' | 'blue'>,
        note: 'Blue agents leave upward; coral agents leave downward. Numbers stay fixed.',
      },
      frames: [
        {
          src: asset('interactions/v4/story/corridor-reorder-challenge.svg'),
          alt: '14 numbered agents from opposing flows approaching a single-lane passage.',
        },
        {
          src: asset('interactions/v4/story/corridor-reorder-solution.svg'),
          alt: 'Highlighted agents yielding and moving through a wider area beside a 1-cell passage.',
        },
        {
          src: asset('interactions/v4/story/corridor-reorder-outcome.svg'),
          alt: 'The same 14 numbered agents separating toward the upper and lower exits after reordering.',
        },
      ],
    },
  ] satisfies CoordinationStory[],
  abstract:
    'Multi-Agent Pathfinding (MAPF) is a fundamental coordination problem in which multiple agents must navigate to individual goals without collisions. Learning-based solvers shift much of the computation from online planning to offline training by learning decentralized policies from expert trajectories, and large-scale imitation learning has produced increasingly capable MAPF models. However, predefined scenario families can leave some coordination problems underrepresented in the training data. When those problems arise on unfamiliar maps, the learned policy may struggle to guide all agents to their goals. To expose agents to a wider range of coordination problems during training, we introduce Evo-MAPF, an LLM-guided evolutionary framework that synthesizes executable code for procedural MAPF scenario generators. The performance gap between the policy and the expert guides fine-tuning allocation, and validation sum-of-costs reduction scores adapted generators and governs policy updates. We fine-tune a state-of-the-art learnable MAPF policy on expert demonstrations from the evolved generators while keeping its architecture fixed. The fine-tuned policy matches or exceeds the original policy’s success rate in every held-out test setting, with gains of up to 59.4 percentage points. On solved scenarios, it also reduces relative sum of costs by up to 52%.',
}
