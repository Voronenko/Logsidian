template:: repo-facts
|Fact |Value|
|--|--|
|Repo:|SPECIFY|
|ECR:|SPECIFY|
|Repo Infra:|SPECIFY|

- @Nataliya Hanziuk
  template:: standup
  @Anastasia Gapon
  @Anhelina
  @Elshan
  @Olha Liulko
  @Sasha
  @Sebastian Lopez
  @Vladyslav
  @Vlad Prymov
  @Vyacheslav
- Database info
  template:: db-facts
  
  | Name | Value |
  |------|--------|
  | 🛢️ Database Type | AWS RDS PostgreSQL |
  | 🔄 Engine Version | 14.6 |
  | 💻 Instance Class | db.t3.micro |
  | 💾 Storage | 20GB gp2 |
  | 🌐 Multi-AZ | No |
  | 📝 Database Name | dev_database |
  | 🔌 Port | 5432 |
  | 👤 Username | postgres |
  | 🔑 Password | Stored in AWS Secrets Manager |
  | 🛡️ Security Group | rds-sg-dev |
  | 🌐 Subnet Group | rds-subnet-group-dev |
  | 📦 IaC Repository | github.com/company/infrastructure-as-code |
  | ⚙️ Terraform Module | terraform/modules/rds |
  | 💾 Backup Retention | 7 days |
  | 🕒 Maintenance Window | Sun:03:00-Sun:04:00 UTC |
  | 🔒 Encryption | Enabled (AWS KMS) |