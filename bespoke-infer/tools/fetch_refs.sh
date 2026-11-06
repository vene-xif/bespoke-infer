#!/bin/bash
# Fetch the published Flash-Next reference set + XeStrata candidates (resumable). Short cases first.
B=/mnt/chonker/bespoke-data/refs/flash-next
U=https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/resolve/main
KL=/mnt/chonker/projects/backends-ab/kl-ds
SHORT="arithmetic_65 en_prose_129 ja_prose_129 rust_code_257 structured_257 zh_tech_257 agent_code_513 python_code_513 sql_code_1025"
LONG="code_4097 natural_4097 wiki2_r0 wiki2_r1 wiki2_r2 wiki2_r3 wiki2_r4 wiki2_r5 wiki2_r6 wiki2_r7 wiki2_r8 wiki2_r9"
get() { # dir case
  local dst=$B/$1/$2.f32
  local want=$(curl -sfI -L "$U/$1/$2.f32" | grep -i '^x-linked-size\|^content-length' | tail -1 | awk '{print $2}' | tr -d '\r')
  if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$want" ]; then echo "have $1/$2"; return; fi
  if [ "$1" = reference ] && [ -f "$KL/$2.f32" ] && [ "$(stat -c %s "$KL/$2.f32")" = "$want" ]; then cp "$KL/$2.f32" "$dst"; echo "copied $1/$2"; return; fi
  for try in 1 2 3 4 5; do curl -sfL -C - -o "$dst" "$U/$1/$2.f32" && break; echo "retry $try $1/$2"; sleep 10; done
  echo "got $1/$2 $(stat -c %s "$dst") want $want"
}
for c in $SHORT; do get candidate-xestrata $c; get reference $c; done
echo SHORT_DONE
for c in $LONG; do get reference $c; get candidate-xestrata $c; done
echo ALL_DONE
