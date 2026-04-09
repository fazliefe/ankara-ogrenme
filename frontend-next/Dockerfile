FROM node:20-slim

WORKDIR /app

# Sadece bağımlılıkları kopyala ve yükle (Cache için)
COPY package*.json ./
RUN npm install

# Kaynak kodları kopyala
COPY . .

EXPOSE 3000

# Geliştirme modunda başlat (Host üzerinden erişim için --host şart)
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "3000"]
