export type EpisodeMapCrop = {
  x: number
  y: number
  side: number
}

export function episodeMapGeometry(
  width: number,
  height: number,
  mapWidth: number,
  mapHeight: number,
  crop: EpisodeMapCrop | null,
) {
  const inset = Math.max(7, Math.min(width, height) * 0.025)
  if (crop) {
    const plotSide = Math.max(1, Math.min(width - inset * 2, height - inset * 2))
    const viewportX = (width - plotSide) / 2
    const viewportY = (height - plotSide) / 2
    const scale = plotSide / crop.side
    return {
      width,
      height,
      scale,
      originX: viewportX - crop.x * scale,
      originY: viewportY - crop.y * scale,
      viewportX,
      viewportY,
      viewportWidth: plotSide,
      viewportHeight: plotSide,
    }
  }

  const scale = Math.min((width - inset * 2) / mapWidth, (height - inset * 2) / mapHeight)
  const viewportWidth = mapWidth * scale
  const viewportHeight = mapHeight * scale
  const viewportX = (width - viewportWidth) / 2
  const viewportY = (height - viewportHeight) / 2
  return {
    width,
    height,
    scale,
    originX: viewportX,
    originY: viewportY,
    viewportX,
    viewportY,
    viewportWidth,
    viewportHeight,
  }
}

export function canvasPointToMap(
  pointX: number,
  pointY: number,
  canvasWidth: number,
  canvasHeight: number,
  mapWidth: number,
  mapHeight: number,
  crop: EpisodeMapCrop | null,
) {
  const geometry = episodeMapGeometry(canvasWidth, canvasHeight, mapWidth, mapHeight, crop)
  return {
    x: Math.min(mapWidth, Math.max(0, (pointX - geometry.originX) / geometry.scale)),
    y: Math.min(mapHeight, Math.max(0, (pointY - geometry.originY) / geometry.scale)),
  }
}
