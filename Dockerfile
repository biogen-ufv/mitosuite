# 0. Species delimitation programs, built from the authors' sources at fixed commits (only the three
#    binaries go to the final image; they need nothing but libc/libm):
#    ABGD (Puillandre et al. 2012) and ASAP (Puillandre et al. 2021), C sources as kept by iTaxoTools
#    (GPL-3; ASAP's stdout wrapper for Python is replaced by plain stdio for the command-line build,
#    and its documented -x seed option, missing from getopt and falling through to -u "spart only"
#    for lack of a break, is enabled for reproducible ranks),
#    and mPTP (Kapli et al. 2017, AGPL-3).
FROM gcc:13 AS delimit_build
RUN apt-get update && apt-get install -y --no-install-recommends autoconf automake libtool flex bison \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /out /src && cd /src \
    && git clone https://github.com/iTaxoTools/ABGDpy && git -C ABGDpy checkout 7452ec2 \
    && git clone https://github.com/iTaxoTools/ASAPy && git -C ASAPy checkout 7cd38ba \
    && git clone https://github.com/Pas-Kapli/mptp && git -C mptp checkout 1f98d29 \
    && cd /src/ABGDpy/src/abgd && make abgd && cp abgd /out/ \
    && cd /src/ASAPy/src/asap && echo "/* command-line build: plain stdio */" > wrapio.h \
    && sed -i 's/"o:l:n:p:d:amuhr:b:"/"o:l:n:p:d:amuhr:b:x:"/' asap.c \
    && sed -i 's|seed_asap=atoi(optarg); /\* give a seed \*/|seed_asap=atoi(optarg); break; /* give a seed */|' asap.c \
    && grep -q "seed_asap=atoi(optarg); break;" asap.c \
    && make asap && cp asap /out/ \
    && cd /src/mptp && ./autogen.sh && ./configure --disable-pdfman --disable-svg && make && cp bin/mptp /out/

FROM condaforge/miniforge3:latest

ENV DEBIAN_FRONTEND=noninteractive

# 1. Instalar dependências do sistema e ferramentas de bioinformática via APT
# (Inclui infernal para busca de rRNAs via Rfam, além de BLAST, tRNAscan-SE e HMMER)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ncbi-blast+ \
    infernal \
    trnascan-se \
    aragorn \
    hmmer \
    muscle \
    minimap2 \
    gnuplot \
    libpng-dev \
    # headless Chrome used by kaleido (PNG/SVG export of Plotly charts)
    libnss3 libnspr4 libasound2t64 libatk-bridge2.0-0t64 libgbm1 libxkbcommon0 \
    libxcomposite1 libxdamage1 libxrandr2 libpango-1.0-0 libcairo2 libcups2t64 fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# 2. Criar ambiente isolado 'app_env' com Python 3.10 para as ferramentas do Bioconda
RUN mamba create -y -n app_env -c conda-forge -c bioconda \
    python=3.10 \
    mitos \
    locarna \
    progressivemauve \
    && mamba clean -a -y

# 3. Adicionar o ambiente 'app_env' como o ambiente Python padrão no PATH global
ENV PATH=/opt/conda/envs/app_env/bin:$PATH

# 3b. Ferramentas do RingMap que faltam (ambiente separado, no FIM do PATH, para não
#     interferir no ambiente do MITOS). Infernal, ARAGORN e BLAST já vêm do APT/app_env.
RUN mamba create -y -n ringmap_tools -c conda-forge -c bioconda \
    "miniprot>=0.13" table2asn mmseqs2 \
    && mamba clean -a -y
ENV PATH=$PATH:/opt/conda/envs/ringmap_tools/bin

# 4. Definir diretório de trabalho e instalar dependências Python do projeto
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && plotly_get_chrome -y
# fonts with arrows/Greek/symbols for exported charts (Liberation alone renders "→" as a box)
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

# aligner for the diversity module (and alignments handed to phylogenetics)
RUN mamba install -y -n ringmap_tools -c conda-forge -c bioconda mafft && mamba clean -a -y

# species delimitation: ASAP, ABGD, mPTP (built above) and FastTree for mPTP's tree
COPY --from=delimit_build /out/ /opt/delimit/bin/
RUN mamba install -y -n ringmap_tools -c conda-forge -c bioconda fasttree && mamba clean -a -y
ENV PATH=$PATH:/opt/delimit/bin

# SmithHunter (mitochondrial small RNAs): aligner, trimming and target predictors in their own
# environment, at the end of the PATH (RNAfold comes from app_env)
RUN mamba create -y -n smith_tools -c conda-forge -c bioconda \
    bowtie2 samtools cutadapt fastp cd-hit rnahybrid miranda \
    && mamba clean -a -y
ENV PATH=$PATH:/opt/conda/envs/smith_tools/bin \
    SMITH_DATA_DIR=/app/data/smithhunter

# Chrome for kaleido (PNG/SVG exports) and PDF reports in a shared place: the containers run as an
# unprivileged user (docker-compose "user"), who cannot read /root
RUN mkdir -p /opt/chrome && cp -r /root/.local/share/choreographer/deps/. /opt/chrome/ \
    && chmod -R a+rX /opt/chrome
ENV BROWSER_PATH=/opt/chrome/chrome-linux64/chrome \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

# HaploGrep 3 (MIT) + PhyloTree 17 (rCRS) for haplogroup classification (Geographic Origin), in the
# image so no manual step is needed; the version and the package checksum are pinned in the script
COPY scripts/haplogrep/get_haplogrep3.sh /tmp/get_haplogrep3.sh
RUN bash /tmp/get_haplogrep3.sh /opt/haplogrep3 && chmod -R a+rX /opt/haplogrep3 && rm /tmp/get_haplogrep3.sh
ENV HAPLOGREP_DIR=/opt/haplogrep3

# 5. Copiar código fonte
COPY . .

# 5b. Motor do RingMap: pacote ringmap/ desta pasta (já copiado acima com o resto do código;
#     em execução vem do volume .:/app, então basta reiniciar o container após editar).
ENV PYTHONPATH=/app/webui/compat:/app \
    ANNOT_DATA_DIR=/app/data/ringmap \
    ANNOT_DB_DIR=/app/data/ringmap/db

# 6. Expor porta e comando de inicialização
EXPOSE 8501
CMD ["uvicorn", "webui.server:root", "--host", "0.0.0.0", "--port", "8501"]
