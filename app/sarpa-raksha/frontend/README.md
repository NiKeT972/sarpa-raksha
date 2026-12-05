# Sarpa Raksha: frontend (React PWA)

Victim app and hospital console. Species and bite-wound models run on-device with `onnxruntime-web`.

```bash
npm install
npm start            # dev server on http://localhost:3000
npm run build        # production build in build/
```

- On `localhost` or a LAN IP, the app talks to the Node backend on port 5000 and the optional Python inference service on port 8000.
- On any public host it runs fully offline: on-device inference, and same-device dispatch (Victim view and Hospital view share `localStorage`).

See the root `README.md` for the full project.
