# ═══════════════════════════════════════════════════════════════════
# BiblioRAPIRO — Infraestructura AWS con Terraform
# Región: sa-east-1 (São Paulo)
# ═══════════════════════════════════════════════════════════════════

terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

# ─────────────────────────────────────────────────────────────────
# DATA SOURCES
# ─────────────────────────────────────────────────────────────────

# AMI más reciente de Amazon Linux 2023
data "aws_ami" "amazon_linux" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["al2023-ami-*-x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# ─────────────────────────────────────────────────────────────────
# VPC Y RED
# ─────────────────────────────────────────────────────────────────

resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_hostnames = true
  enable_dns_support   = true

  tags = { Name = "${var.proyecto}-vpc" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.proyecto}-igw" }
}

# Subnet pública — EC2
resource "aws_subnet" "publica" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.0.1.0/24"
  availability_zone       = "${var.region}a"
  map_public_ip_on_launch = true

  tags = { Name = "${var.proyecto}-subnet-publica" }
}

# Subnet privada — RDS (necesita dos AZ)
resource "aws_subnet" "privada_a" {
  vpc_id            = aws_vpc.main.id
  cidr_block        = "10.0.2.0/24"
  availability_zone = "${var.region}a"

  tags = { Name = "${var.proyecto}-subnet-privada-a" }
}

resource "aws_subnet" "privada_b" {
  vpc_id            = aws_vpc.main.id
  cidr_block        = "10.0.3.0/24"
  availability_zone = "${var.region}b"

  tags = { Name = "${var.proyecto}-subnet-privada-b" }
}

# Tabla de rutas pública
resource "aws_route_table" "publica" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }

  tags = { Name = "${var.proyecto}-rt-publica" }
}

resource "aws_route_table_association" "publica" {
  subnet_id      = aws_subnet.publica.id
  route_table_id = aws_route_table.publica.id
}

# ─────────────────────────────────────────────────────────────────
# SECURITY GROUPS
# ─────────────────────────────────────────────────────────────────

# EC2 — permite SSH, backend Flask y WebSocket
resource "aws_security_group" "ec2" {
  name        = "${var.proyecto}-sg-ec2"
  description = "BiblioRAPIRO EC2 backend"
  vpc_id      = aws_vpc.main.id

  # SSH (solo desde tu IP para mayor seguridad)
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "SSH"
  }

  # Backend Flask + WebSocket
  ingress {
    from_port   = 5000
    to_port     = 5000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Flask backend y WebSocket"
  }

  # HTTP (para servir la interfaz iPad)
  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTP"
  }

  # Prometheus
  ingress {
    from_port   = 9090
    to_port     = 9090
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Prometheus"
  }

  # Grafana
  ingress {
    from_port   = 3000
    to_port     = 3000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Grafana"
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "${var.proyecto}-sg-ec2" }
}

# RDS — solo accesible desde EC2
resource "aws_security_group" "rds" {
  name        = "${var.proyecto}-sg-rds"
  description = "BiblioRAPIRO RDS PostgreSQL"
  vpc_id      = aws_vpc.main.id

  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.ec2.id]
    description     = "PostgreSQL desde EC2"
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "${var.proyecto}-sg-rds" }
}

# ─────────────────────────────────────────────────────────────────
# IAM — permisos para EC2
# ─────────────────────────────────────────────────────────────────

resource "aws_iam_role" "ec2_role" {
  name = "${var.proyecto}-ec2-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })

  tags = { Name = "${var.proyecto}-ec2-role" }
}

# Política para acceder a S3
resource "aws_iam_role_policy" "ec2_s3" {
  name = "${var.proyecto}-ec2-s3-policy"
  role = aws_iam_role.ec2_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:PutObject",
        "s3:GetObject",
        "s3:DeleteObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.imagenes.arn,
        "${aws_s3_bucket.imagenes.arn}/*"
      ]
    }]
  })
}

resource "aws_iam_instance_profile" "ec2_profile" {
  name = "${var.proyecto}-ec2-profile"
  role = aws_iam_role.ec2_role.name
}

# ─────────────────────────────────────────────────────────────────
# S3 — almacenamiento de imágenes
# ─────────────────────────────────────────────────────────────────

resource "aws_s3_bucket" "imagenes" {
  bucket        = "${var.proyecto}-imagenes-${var.account_id}"
  force_destroy = true

  tags = { Name = "${var.proyecto}-imagenes" }
}

resource "aws_s3_bucket_versioning" "imagenes" {
  bucket = aws_s3_bucket.imagenes.id
  versioning_configuration { status = "Disabled" }
}

resource "aws_s3_bucket_public_access_block" "imagenes" {
  bucket                  = aws_s3_bucket.imagenes.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ─────────────────────────────────────────────────────────────────
# RDS — PostgreSQL
# ─────────────────────────────────────────────────────────────────

resource "aws_db_subnet_group" "main" {
  name       = "${var.proyecto}-db-subnet-group"
  subnet_ids = [aws_subnet.privada_a.id, aws_subnet.privada_b.id]
  tags       = { Name = "${var.proyecto}-db-subnet-group" }
}

resource "aws_db_instance" "postgres" {
  identifier        = "${var.proyecto}-db"
  engine            = "postgres"
  engine_version    = "16.9"
  instance_class    = "db.t3.micro"   # free tier eligible
  allocated_storage = 20
  storage_type      = "gp2"

  db_name  = var.db_nombre
  username = var.db_usuario
  password = var.db_password

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.rds.id]

  # Free tier — sin Multi-AZ ni backups largos
  multi_az               = false
  backup_retention_period = 0
  skip_final_snapshot    = true
  publicly_accessible    = false

  tags = { Name = "${var.proyecto}-db" }
}

# ─────────────────────────────────────────────────────────────────
# EC2 — servidor del backend
# ─────────────────────────────────────────────────────────────────

resource "aws_key_pair" "main" {
  key_name   = "${var.proyecto}-key"
  public_key = file(var.ssh_public_key_path)
}

resource "aws_instance" "backend" {
  ami                    = data.aws_ami.amazon_linux.id
  instance_type          = "t3.medium"   # free tier eligible
  subnet_id              = aws_subnet.publica.id
  vpc_security_group_ids = [aws_security_group.ec2.id]
  iam_instance_profile   = aws_iam_instance_profile.ec2_profile.name
  key_name               = aws_key_pair.main.key_name

  # Script de inicio: instala Python, dependencias y arranca el backend
  user_data = templatefile("${path.module}/user_data.sh", {
    db_url        = "postgresql://${var.db_usuario}:${var.db_password}@${aws_db_instance.postgres.endpoint}/${var.db_nombre}"
    s3_bucket     = aws_s3_bucket.imagenes.bucket
    secret_key    = var.secret_key
    region        = var.region
  })

  root_block_device {
    volume_size = 50
    volume_type = "gp2"
  }

  tags = { Name = "${var.proyecto}-backend" }
}

# IP elástica — la IP pública no cambia si reiniciás la instancia
resource "aws_eip" "backend" {
  instance = aws_instance.backend.id
  domain   = "vpc"
  tags     = { Name = "${var.proyecto}-eip" }
}
