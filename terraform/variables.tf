# ═══════════════════════════════════════════════════════════════════
# BiblioRAPIRO — Variables de Terraform
# ═══════════════════════════════════════════════════════════════════

variable "region" {
  description = "Región AWS"
  type        = string
  default     = "sa-east-1"
}

variable "proyecto" {
  description = "Nombre del proyecto (prefijo de todos los recursos)"
  type        = string
  default     = "biblirapiro"
}

variable "account_id" {
  description = "ID de cuenta AWS (para nombres únicos de S3)"
  type        = string
}

variable "db_nombre" {
  description = "Nombre de la base de datos PostgreSQL"
  type        = string
  default     = "biblirapiro"
}

variable "db_usuario" {
  description = "Usuario de la base de datos"
  type        = string
  default     = "biblirapiro_user"
}

variable "db_password" {
  description = "Contraseña de la base de datos"
  type        = string
  sensitive   = true
}

variable "secret_key" {
  description = "Clave secreta de Flask"
  type        = string
  sensitive   = true
  default     = "biblirapiro-prod-key-2026"
}

variable "ssh_public_key_path" {
  description = "Ruta a la clave SSH pública para acceder al EC2"
  type        = string
  default     = "~/.ssh/biblirapiro.pub"
}
