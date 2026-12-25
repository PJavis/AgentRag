export interface Model {
  id: string
  name: string
  provider: string
  type: 'language' | 'embedding' | 'vision'
  is_default: boolean
}

export interface ModelDefaults {
  default_chat_model: string
  default_language_model: string
  default_embedding_model: string
}
