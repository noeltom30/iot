import { existsSync } from 'node:fs';
import { resolve, sep } from 'node:path';

const root = resolve(import.meta.dir, '..');
const apiPort = Number(process.env.API_PORT || 8000);
if (!Number.isInteger(apiPort) || apiPort < 1 || apiPort > 65535) throw new Error('API_PORT must be an integer from 1 to 65535.');
const apiOrigin = `http://127.0.0.1:${apiPort}`;
const candidates = process.platform === 'win32'
  ? ['.venv-win/Scripts/python.exe', '.venv/Scripts/python.exe']
  : ['.venv/bin/python'];
const python = process.env.PYTHON || candidates.map(p => resolve(root, p)).find(existsSync) || 'python';
const children: ReturnType<typeof Bun.spawn>[] = [];
function launch(cmd: string[]) {
  const child = Bun.spawn(cmd, { cwd: root, stdout: 'inherit', stderr: 'inherit', env: { ...process.env, API_PORT: String(apiPort) } });
  children.push(child);
  return child;
}
function stop() { children.forEach(child => child.kill()); }
process.on('exit', stop);
process.on('SIGINT', () => process.exit(0));
process.on('SIGTERM', () => process.exit(0));
// Refuse an occupied API port rather than accidentally attaching to another app.
try {
  const probe = Bun.listen({ hostname: '127.0.0.1', port: apiPort, socket: { data() {} } });
  probe.stop(true);
} catch { throw new Error(`Port ${apiPort} is occupied. Stop the previous analysis server or choose another API_PORT.`); }
const api = launch([python, '-m', 'src.api']);
let ready = false;
for (let i = 0; i < 120; i++) {
  if (api.exitCode !== null) throw new Error('Python API exited. Install requirements.txt with the selected Python interpreter.');
  try { ready = (await fetch(`${apiOrigin}/api/status`)).ok; } catch {}
  if (ready) break;
  await Bun.sleep(500);
}
if (!ready) throw new Error('Python API did not become ready within 60 seconds.');
if (Bun.argv[2] === 'dev') {
  const vite = launch([process.execPath, '--bun', 'node_modules/vite/bin/vite.js']);
  await Promise.race([api.exited, vite.exited]);
  process.exit(1);
} else {
  if (!existsSync(resolve(root, 'dist/index.html'))) throw new Error('Run bun run build first.');
  const dist = resolve(root, 'dist');
  const server = Bun.serve({
    hostname: '127.0.0.1', port: Number(process.env.PORT || 3000), maxRequestBodySize: 20 * 1024 * 1024,
    async fetch(request) {
      const url = new URL(request.url);
      if (url.pathname.startsWith('/api/')) {
        const upstream = new URL(url.pathname + url.search, apiOrigin);
        try { return await fetch(new Request(upstream, request)); }
        catch { return Response.json({ error: 'Analysis service unavailable.' }, { status: 503 }); }
      }
      const path = resolve(dist, '.' + decodeURIComponent(url.pathname));
      if (path !== dist && !path.startsWith(dist + sep)) return new Response('Not found', { status: 404 });
      const file = Bun.file(path);
      if (path !== dist && await file.exists()) return new Response(file);
      if (url.pathname !== '/') return new Response('Not found', { status: 404 });
      return new Response(Bun.file(resolve(dist, 'index.html')));
    },
  });
  console.log(`Arm Motion Lab: ${server.url}`);
  await api.exited;
  server.stop();
  process.exit(1);
}
