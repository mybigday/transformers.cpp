// Starts the app of App.tsx and waits for its result: node run.mjs <command that starts it>...
// The app has to see the files of this computer, as in a simulator of iOS.
import { spawn } from 'node:child_process'
import { cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const [command, ...args] = process.argv.slice(2)
const dir = mkdtempSync(join(tmpdir(), 'tfcpp-'))
const json = (name, value) => writeFileSync(join(dir, name), JSON.stringify(value))
mkdirSync(join(dir, 'onnx'))
cpSync(join(dirname(fileURLToPath(import.meta.url)), '../fixtures/generation/growing.onnx'), join(dir, 'onnx/model.onnx'))
json('config.json', { model_type: 'gpt2', architectures: ['GPT2LMHeadModel'], max_position_embeddings: 32 })
const vocab = Object.fromEntries(Array.from({ length: 32 }, (_, i) => [`w${i}`, i]))
json('tokenizer.json', { added_tokens: [], pre_tokenizer: { type: 'WhitespaceSplit' }, model: { type: 'WordLevel', unk_token: 'w0', vocab } })
json('tokenizer_config.json', { chat_template: '{% for m in messages %}{{ m.content }}{% endfor %}' })

const end = (result) => {
  console.log(result)
  rmSync(dir, { recursive: true, force: true })
  process.exit(result.startsWith('ok') ? 0 : 1)
}
createServer(async (request, response) => {
  if (request.url === '/dir') return response.end(dir)
  let body = ''
  for await (const chunk of request) body += chunk
  response.end()
  if (request.url === '/result') end(body)
}).listen(8099, () => {
  spawn(command, args, { stdio: 'inherit' }).on('error', (e) => end(String(e)))
  setTimeout(() => end('no result in 10 minutes'), 600_000) // a simulator on a busy computer takes some to start an app
})
