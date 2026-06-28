# Empacotamento Bidimensional — Trabalho Prático de Otimização de Sistemas

Implementação e análise comparativa de três abordagens para o **problema de empacotamento bidimensional de retângulos** (2D Bin Packing), desenvolvido como trabalho prático da disciplina **Otimização de Sistemas** — PUC Minas.

---

## Problema

Dado um conjunto de itens retangulares com larguras $w_i$ e alturas $h_i$, e um recipiente de dimensões $W \times H$, o objetivo é posicionar o máximo de itens dentro do recipiente sem sobreposição, minimizando o espaço não utilizado.

O problema pertence à classe NP-*hard*, tornando indispensável o estudo comparativo entre métodos exatos e heurísticos.

---

## Abordagens Implementadas

| Algoritmo | Tipo | Garantia de ótimo |
|-----------|------|-------------------|
| **MIP** — Programação Inteira Mista (Big-M + Branch & Bound) | Exato | Sim (para $n \leq 10$) |
| **BLF** — Bottom-Left Fill | Heurístico | Não |
| **SBF** — Skyline Best-Fit | Heurístico | Não |

### MIP (Branch and Bound)
Formulação com variáveis binárias de não-sobreposição e restrições Big-M. Resolvido via solver CBC (PuLP). Intratável para $n \geq 20$ dentro do limite de 30 segundos.

### BLF — Bottom-Left Fill
Ordena itens por área decrescente e insere cada um na posição válida mais baixa e mais à esquerda. Complexidade $O(n^2 \cdot C)$ onde $C$ é o número de cantos candidatos.

### SBF — Skyline Best-Fit
Mantém um perfil dinâmico (*skyline*) da superfície disponível. A cada passo, seleciona o item que melhor preenche o segmento de menor altura do skyline, minimizando o desperdício local.

---

## Estudo Experimental

- **6 tamanhos de instância:** $n \in \{10, 20, 30, 40, 50, 75\}$
- **2 distribuições:** uniforme e mista
- **10 sementes** por configuração → 120 execuções por algoritmo
- **Métricas:** aproveitamento médio ± desvio padrão, tempo de execução

### Resultados principais

- BLF e SBF atingem aproveitamento médio entre **76% e 94%** em todas as configurações.
- BLF superou SBF em **11 das 12 configurações** avaliadas.
- Ambas as heurísticas executam em **menos de 500 ms** mesmo para $n = 75$.
- O MIP, embora ótimo para $n = 10$, torna-se **intratável** para instâncias maiores.

---

## Estrutura do Repositório

```
.
├── src/
│   ├── bin_packing.py       # Implementação dos três algoritmos + gerador de instâncias
│   ├── experimentos.py      # Script de experimentos, tabelas e geração de figuras
│   └── resultados/          # Figuras geradas (cenários e gráficos de análise)
│
├── artigo/
│   ├── artigo.tex           # Artigo completo no formato SBC
│   ├── bibliografia.bib     # Referências bibliográficas (todas ≥ 2023)
│   ├── sbc-template.sty     # Estilo SBC
│   ├── sbc.bst              # Estilo bibliográfico SBC
│   └── figuras/             # Figuras utilizadas no artigo
│
├── artigo.pdf               # PDF compilado do artigo
└── README.md
```

---

## Como Executar

### Dependências

```bash
pip install pulp matplotlib
```

> O solver CBC é instalado automaticamente com o PuLP.

### Reproduzir os experimentos

```bash
cd src
python experimentos.py
```

O script executa todas as 120 configurações, imprime a tabela de resultados no terminal e salva as figuras em `src/resultados/`.

### Compilar o artigo

```bash
cd artigo
pdflatex artigo.tex
bibtex artigo
pdflatex artigo.tex
pdflatex artigo.tex
```

---

## Referências

As referências utilizadas no artigo são todas de 2023 ou mais recentes, cobrindo:
- Revisões sistemáticas sobre MIP e Branch & Bound
- Heurísticas construtivas para empacotamento retangular
- Algoritmos meta-heurísticos híbridos para variantes do problema

---

## Autor

**Daniel Valadares de Souza Felix**  
Ciência da Computação — PUC Minas  
Disciplina: Otimização de Sistemas — Prof. Maury Gouvêa
