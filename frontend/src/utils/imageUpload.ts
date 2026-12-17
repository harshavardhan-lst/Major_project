import type { UploadLimits } from '../types/api'
import { formatBytes } from './display'

export const defaultUploadLimits: UploadLimits = { max_bytes: 8 * 1024 ** 2, max_edge: 8192, max_pixels: 24_000_000 }
export const acceptedImages = '.jpg,.jpeg,.png,image/jpeg,image/png'

function readHeader(file: File) {
  return new Promise<Uint8Array>((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error('The file header could not be read.'))
    reader.onload = () => resolve(new Uint8Array(reader.result as ArrayBuffer))
    reader.readAsArrayBuffer(file.slice(0, 8))
  })
}

async function getDimensions(file: File): Promise<[number, number]> {
  const url = URL.createObjectURL(file)
  try {
    return await new Promise((resolve, reject) => {
      const image = new Image()
      image.onload = () => resolve([image.naturalWidth, image.naturalHeight])
      image.onerror = () => reject(new Error('This file could not be decoded as an image.'))
      image.src = url
    })
  } finally { URL.revokeObjectURL(url) }
}

export function checkLimits(file: File, limits: UploadLimits, size?: [number, number]) {
  if (!/\.(jpg|jpeg|png)$/i.test(file.name) || (file.type && !['image/jpeg', 'image/png', 'application/octet-stream'].includes(file.type))) {
    throw new Error('Choose a JPG, JPEG, or PNG image.')
  }
  if (!file.size) throw new Error('The selected file is empty.')
  if (file.size > limits.max_bytes) throw new Error(`The image exceeds the ${formatBytes(limits.max_bytes)} upload limit.`)
  if (size && (Math.max(...size) > limits.max_edge || size[0] * size[1] > limits.max_pixels)) {
    throw new Error('The image exceeds the configured dimension limits.')
  }
}

export async function inspectFile(file: File, limits: UploadLimits, readDimensions = getDimensions) {
  checkLimits(file, limits)
  const bytes = await readHeader(file)
  const isPng = [137, 80, 78, 71, 13, 10, 26, 10].every((value, index) => value === bytes[index])
  const isJpeg = [255, 216, 255].every((value, index) => value === bytes[index])
  if (/\.png$/i.test(file.name) ? !isPng : !isJpeg) {
    throw new Error('The file extension does not match a supported image format.')
  }
  const dimensions = await readDimensions(file)
  checkLimits(file, limits, dimensions)
  return dimensions
}
