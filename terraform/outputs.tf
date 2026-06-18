# ═══════════════════════════════════════════════════════════════════
# BiblioRAPIRO — Outputs de Terraform
# Lo que se muestra después de terraform apply
# ═══════════════════════════════════════════════════════════════════

output "backend_ip" {
  description = "IP pública del backend (EC2)"
  value       = aws_eip.backend.public_ip
}

output "backend_url" {
  description = "URL del backend"
  value       = "http://${aws_eip.backend.public_ip}:5000"
}

output "ipad_url" {
  description = "URL de la interfaz iPad"
  value       = "http://${aws_eip.backend.public_ip}:5000/ipad"
}

output "db_endpoint" {
  description = "Endpoint de PostgreSQL (interno)"
  value       = aws_db_instance.postgres.endpoint
  sensitive   = true
}

output "s3_bucket" {
  description = "Nombre del bucket S3"
  value       = aws_s3_bucket.imagenes.bucket
}

output "ssh_command" {
  description = "Comando para conectarse al EC2 por SSH"
  value       = "ssh -i ~/.ssh/biblirapiro ec2-user@${aws_eip.backend.public_ip}"
}

output "cliente_pi_comando" {
  description = "Comando para correr el cliente Pi apuntando al cloud"
  value       = "python cliente_pi.py --url http://${aws_eip.backend.public_ip}:5000"
}
