import { useOutletContext } from 'react-router-dom'

interface Preview {
  id: string
  file: File
}

export function useInspectionPreview() {
  return useOutletContext<{ preview?: Preview; setPreview: (preview?: Preview) => void }>()
}
