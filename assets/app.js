const ui = new WebUI();

const videoIframe = document.getElementById('video');

ui.on_message("frame", (dados) => {
  const frame = dados.frame;
  videoIframe.src = `data:image/jpeg;base64,${frame}`;
});


/* ====== TELEMETRIA DA PLACA ====== */
const botaoTelemetria = document.getElementById("botao-telemetria");
const painelTelemetria = document.getElementById("painel-telemetria");
const usoCPU = document.getElementById("uso-cpu");
const tempCPU = document.getElementById("temp-cpu");
const totalRAM = document.getElementById("total-ram");
const usoRAM = document.getElementById("uso-ram");

let buscandoDados = false;

async function buscarDados() {
    if (buscandoDados) return;

    buscandoDados = true;
    let dados = null;

    try {
        const resposta = await fetch("/telemetria_placa");

        if (!resposta.ok) {
            throw new Error(`[ERRO]: Erro na requisição: ${resposta.status}`);
        }

        dados = await resposta.json();
        imprimirDados(dados);

    } catch (erro) {
        console.error('[ERRO]:', erro);

    } finally {
        buscandoDados = false;
    }
}

function imprimirDados(dadosTelemetria) {
    usoCPU.innerText = dadosTelemetria.uso_cpu !== null 
        ? `Uso da CPU: ${dadosTelemetria.uso_cpu}%` 
        : "Uso da CPU: --";

    tempCPU.innerText = dadosTelemetria.temp_cpu !== null 
        ? `Temperatura da CPU: ${dadosTelemetria.temp_cpu}°C` 
        : "Temperatura da CPU: --";

    if (dadosTelemetria.ram_usada !== null && dadosTelemetria.ram_total !== null) {
        usoRAM.innerText = `Uso de RAM: ${dadosTelemetria.ram_usada}GB`;
        totalRAM.innerText = ` / ${dadosTelemetria.ram_total}GB`;
    } else {
        usoRAM.innerText = "Uso de RAM: --";
        totalRAM.innerText = " / --";
    }
}


let timerTelemetria = null;
let painelAberto = false;
botaoTelemetria.addEventListener("click", () => {
  if (!painelAberto) {
    painelTelemetria.style.display = "block";
    painelAberto = true;
    buscarDados();

    if (!timerTelemetria) {
        timerTelemetria = setInterval(buscarDados, 1000);
    }
  }

  else {
    painelAberto = false;
    painelTelemetria.style.display = "none";
    clearInterval(timerTelemetria);
    timerTelemetria = null;
  }
});

/* ====== BOTÃO PAUSAR CAMERA ====== */
const botaoCamera = document.getElementById("pausar-camera");
const mensagemCamera = document.getElementById("mensagem-camera");

botaoCamera.addEventListener("click", () => {
  ui.send_message("alternar_estado_camera", {})
});

let timerCamera = null;
ui.on_message("estado_camera_alterado", (dados) => {
  const estadoCameraPausada = dados.estado;

  if (timerCamera) {
    clearTimeout(timerCamera);
    timerCamera = null;
  }

  if (estadoCameraPausada === null) {
    mensagemCamera.className = "erro";
    mensagemCamera.innerText = "[ERRO]: Não foi possivel alternar a camera";
  }

  else if (estadoCameraPausada) {
    botaoCamera.classList.toggle("pausada", estadoCameraPausada);
    mensagemCamera.className = "sucesso";
    mensagemCamera.innerText = "[SUCESSO]: Camera pausada";
  }

  else {
    botaoCamera.classList.toggle("pausada", estadoCameraPausada);
    mensagemCamera.className = "sucesso";
    mensagemCamera.innerText = "[SUCESSO]: Camera retomada";
  }

  timerCamera = setTimeout(() => {
    mensagemCamera.innerText = "";
    mensagemCamera.className = "";
    timerCamera = null;
  }, 2000);
});