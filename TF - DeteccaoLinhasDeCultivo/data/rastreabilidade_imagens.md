# Rastreabilidade das Imagens — Detecção de Linhas de Cultivo

Registro das 15 imagens selecionadas para os experimentos de Processamento Digital de Imagens (PDI), extraídas do conjunto **CRDLD v3.0 (*CropRow Detection Lincoln Dataset*)** e armazenadas em `data/raw/`.

## Informações Gerais

- **Total de imagens:** 15 (8 de milho e 7 de beterraba-açucareira)
- **Formato e resolução:** PNG, RGB (3 canais), **1280 × 720 px**
- **Anotação original (*ground truth*):** 5 linhas de cultivo anotadas por imagem (subconjunto `test` do CRDLD v3.0)

## Tabela de Rastreabilidade

| ID | Arquivo | Arquivo original (CRDLD v3.0) | Cultura | Cenário / Dificuldade | Principal característica (foco em PDI) | Observações para os experimentos |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | `Imagem_0.png` | `_Color_1653656138974.90551757812500.png` (`test/3`) | Milho | **Média** — Estágio inicial, palhada densa e baixa luz | Mudas finas com baixa área verde sobre palhada seca escura | Iluminação nublada/baixa; presença de casas e árvores no horizonte exige recorte de ROI no topo. |
| **1** | `Imagem_1.png` | `_Color_1653656977673.64257812500000.png` (`test/1`) | Milho | **Alta** — Plantas muito pequenas e alta textura de fundo | Sinal verde extremamente esparso camuflado na palhada | Pedras claras e palha densa geram ruído de fundo; operações morfológicas agressivas podem apagar as mudas. |
| **2** | `Imagem_2.png` | `_Color_1653906148117.01440429687500.png` (`test/1`) | Beterraba | **Baixa** (Referência) — Linhas bem definidas sob sol moderado | Bom contraste vegetação/solo com sombras leves sob as folhas | Solo muito pedregoso, leve brilho especular nas folhas, poucas daninhas (canto inferior direito) e horizonte com céu/árvores. |
| **3** | `Imagem_3.png` | `_Color_1653906472564.36694335937500.png` (`test/5`) | Beterraba | **Média** — Falhas na linha (*discontinuities*) | Lacuna extensa sem plantas na fileira esquerda em primeiro plano | Testa a robustez do ajuste geométrico de retas (ex.: Hough/RANSAC) frente a falhas; luz difusa e leve inclinação do terreno. |
| **4** | `Imagem_4.png` | `_Color_1653906675575.62011718750000.png` (`test/4`) | Beterraba | **Baixa** (Referência) — Iluminação difusa e linhas regulares | Separação limpa entre fileiras sem sombras fortes | Câmera apontada para o solo (quase sem horizonte), solo pedregoso, pequenas falhas pontuais e uma daninha isolada na base. |
| **5** | `Imagem_5.png` | `_Color_1653906921643.88745117187500.png` (`test/6`) | Beterraba | **Média** — Trilha de pneu (*tyre tracks / tramline*) | Faixa larga de solo compactado sem vegetação ao lado da linha central | Gera assimetria no espaçamento entre fileiras; testa algoritmos que assumem periodicidade uniforme entre linhas. |
| **6** | `Imagem_6.png` | `_Color_1653907745302.73754882812500.png` (`test/2`) | Beterraba | **Alta** — Plantas pequenas, falhas e curvatura/declive | Baixa densidade foliar no primeiro plano com leve curva nas linhas | Solo irregular/pedregoso e cerca viva verde no topo da imagem, que pode causar falsos positivos na segmentação de vegetação. |
| **7** | `Imagem_7.png` | `_Color_1655455767763.68896484375000.png` (`test/6`) | Milho | **Baixa** (Referência) — Milho jovem alinhado | Fileiras retas, contínuas e bem espaçadas sobre palhada | Iluminação difusa homogênea e pouco ruído de invasoras; bom caso base para calibrar segmentação de verde (ex.: ExG) em milho. |
| **8** | `Imagem_8.png` | `_Color_1655455777775.54345703125000.png` (`test/7`) | Milho | **Média** — Erva daninha grande isolada na entrelinha | Touceira verde volumosa fora da linha ao lado da fileira central | Forte falso positivo localizado no primeiro plano, capaz de distorcer projeções verticais ou centróides sem filtragem espacial. |
| **9** | `Imagem_9.png` | `_Color_1655455817867.15698242187500.png` (`test/5`) | Milho | **Baixa–Média** — Milho desenvolvido com daninhas esparsas | Folhas maiores projetando-se lateralmente e invasoras dispersas | Maior cobertura verde facilita a segmentação, mas aumenta a largura aparente das linhas; enquadramento sem horizonte. |
| **10** | `Imagem_10.png` | `_Color_1655455825558.54687500000000.png` (`test/5`) | Milho | **Baixa** (Referência) — Milho desenvolvido e limpo | Linhas densas, contínuas e bem demarcadas sob luz uniforme | Mínima interferência de ervas daninhas e ótimo contraste cor/palhada; excelente referência de melhor caso para milho. |
| **11** | `Imagem_11.png` | `_Color_1655455837906.25610351562500.png` (`test/7`) | Milho | **Alta** — Infestação moderada de ervas daninhas | Múltiplas plantas daninhas médias preenchendo a entrelinha direita | A proximidade entre invasoras e cultura tende a fundir linha e entrelinha na máscara binária, exigindo boa filtragem geométrica. |
| **12** | `Imagem_12.png` | `_Color_1655455860962.48706054687500.png` (`test/7`) | Milho | **Muito Alta** (Extremo) — Infestação densa de daninhas (*dense weed*) | Tapete quase contínuo de ervas daninhas verdes cobrindo o solo | Caso crítico para PDI clássico baseado apenas em cor (ExG/HSV), pois as invasoras têm tonalidade semelhante à cultura. |
| **13** | `Imagem_13.png` | `s301d_Color_1624386259202.78393554687500.png` (`test/3`) | Beterraba | **Alta** — Sol forte, sombras projetadas e reflexo especular | Alto contraste com folhas saturadas (brilho branco) e sombras densas | Reflexos especulares reduzem a componente verde das folhas e sombras escurecem o solo/folhagem; exige normalização cromática. |
| **14** | `Imagem_14.png` | `s304d_Color_1624388002353.12060546875000.png` (`test/10`) | Beterraba | **Muito Alta** — Sombra frontal (*front shadow*) + falhas severas | Sombra do robô/operador cobrindo metade da cena + grandes falhas | Forte variação abrupta de luminosidade (sol estourado vs. sombra escura azulada) combinada com plantas pequenas e espaçadas. |

## Distribuição por Nível de Dificuldade

- **Baixa / Referência (4):** `Imagem_2`, `Imagem_4`, `Imagem_7`, `Imagem_10`
- **Baixa–Média / Média (5):** `Imagem_0`, `Imagem_3`, `Imagem_5`, `Imagem_8`, `Imagem_9`
- **Alta (4):** `Imagem_1`, `Imagem_6`, `Imagem_11`, `Imagem_13`
- **Muito Alta / Casos Extremos (2):** `Imagem_12`, `Imagem_14`
