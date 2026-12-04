# GUI front end: the React app is built once with Vite, then served by nginx, which also forwards
# /api and /ws to the back end container. Built from the repository root (see docker-compose.yml).

FROM node:20-alpine AS build
WORKDIR /app
COPY gui/frontend/package.json gui/frontend/package-lock.json ./
RUN npm ci
COPY gui/frontend/ ./
RUN npm run build

FROM nginx:1.27-alpine
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
