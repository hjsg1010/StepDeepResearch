# Step-DeepResearch Architecture

이 문서는 [Step-DeepResearch Technical Report (arXiv:2512.20491)](https://arxiv.org/abs/2512.20491) 논문을 기반으로 구현된 Deep Research Agent의 아키텍처를 설명합니다.

## 목차

1. [개요](#개요)
2. [핵심 설계 철학](#핵심-설계-철학)
3. [시스템 아키텍처](#시스템-아키텍처)
4. [핵심 컴포넌트](#핵심-컴포넌트)
5. [ReAct 에이전트 패턴](#react-에이전트-패턴)
6. [도구 시스템](#도구-시스템)
7. [컨텍스트 관리](#컨텍스트-관리)
8. [실행 흐름](#실행-흐름)
9. [코드 구조](#코드-구조)
10. [LangGraph와의 비교](#langgraph와의-비교)

---

## 개요

Step-DeepResearch는 StepFun에서 개발한 **비용 효율적인 엔드-투-엔드 딥 리서치 에이전트**입니다. 32B 파라미터의 단일 모델(step-dr-1)로 OpenAI Deep Research와 동등한 성능을 달성하면서, 10배 이상 저렴한 비용을 제공합니다.

### 핵심 특징

- **ReAct 패러다임**: Reasoning + Acting의 동적 루프 기반 설계
- **단일 에이전트 아키텍처**: 복잡한 다중 에이전트 오케스트레이션 없이 하나의 에이전트로 전체 리서치 수행
- **Atomic Capabilities 내재화**: Planning, Information Seeking, Reflection, Report Generation 능력이 모델 레벨에서 통합
- **Agentic Optimization Path**: Mid-Training → SFT → RL의 단계적 최적화

### 벤치마크 성능 (ResearchRubrics)

| 모델 | 점수 |
|------|------|
| Gemini DeepResearch | 63.69 |
| **Step-DeepResearch** | **61.42** |
| OpenAI DeepResearch | 60.67 |
| Kimi-k2-thinking | 56.17 |

---

## 핵심 설계 철학

### 1. "Next Token Prediction" → "Next Atomic Action"

기존 LLM의 학습 목표인 "다음 토큰 예측"에서 **"다음 원자적 행동 결정"**으로 학습 목표를 재정의했습니다.

```
기존: P(next_token | context)
Step-DR: P(next_action | context, plan, observations)
```

### 2. Atomic Capabilities (원자적 능력)

복잡한 리서치 태스크를 4가지 훈련 가능한 원자적 능력으로 분해:

1. **Planning (계획)**: 리서치 질문 분석 및 단계별 계획 수립
2. **Information Seeking (정보 탐색)**: 웹 검색, URL 열기, 정보 수집
3. **Reflection & Cross-validation (반성 및 교차 검증)**: 수집된 정보 평가 및 검증
4. **Report Generation (보고서 생성)**: 최종 분석 보고서 작성

### 3. Closed-Loop Reflection

단일 추론 패스 내에서 **폐쇄 루프 반성 및 동적 수정**을 수행합니다:

```
[계획] → [실행] → [관찰] → [반성] → [수정] → [계획]...
```

---

## 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          사용자 인터페이스                                │
│              (CLI / Web UI / API Client / demo/server.py)               │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     cortex/server/http_server.py                         │
│                  (FastAPI + WebSocket + Tracing)                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       demo/dr_agent/dr_agent.py                          │
│                      Deep Research Agent Factory                         │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  make_dr_agent() - ReActAgent 인스턴스 생성                       │    │
│  │  init_dr_tools() - 4개 도구 초기화                                │    │
│  │  get_dr_agent_config() - 기본 설정 로드                           │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    cortex/agents/react_agent.py                          │
│                         ReActAgent (핵심)                                │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  _step() - 단일 ReAct 스텝 실행                                   │    │
│  │  process_messages() - 메시지 처리 및 모델 호출                     │    │
│  │  run_tool_call() - 도구 실행                                      │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
           ┌─────────────────────┼─────────────────────┐
           │                     │                     │
           ▼                     ▼                     ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│  BaseStepAgent   │  │    ToolSet       │  │  ModelProvider   │
│ (스텝 기반 실행)  │  │  (도구 관리)      │  │  (모델 연결)     │
│                  │  │                  │  │                  │
│ • 컨텍스트 관리   │  │ • 도구 등록      │  │ • StepFun API   │
│ • 토큰 추정      │  │ • 스키마 관리    │  │ • 스트리밍 지원  │
│ • Force Final   │  │ • 도구 호출      │  │ • Thinking 파싱  │
└──────────────────┘  └──────────────────┘  └──────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           demo/tools/                                    │
│                        4가지 핵심 도구                                    │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐        │
│  │   shell    │  │batch_web_  │  │    file    │  │    todo    │        │
│  │            │  │  surfer    │  │            │  │            │        │
│  │ • 명령실행 │  │ • 배치검색 │  │ • 파일읽기 │  │ • 계획관리 │        │
│  │ • 스크립트 │  │ • URL열기  │  │ • 파일쓰기 │  │ • 상태추적 │        │
│  └────────────┘  └────────────┘  └────────────┘  └────────────┘        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 핵심 컴포넌트

### 1. BaseAgent (`cortex/agents/base_agent.py`)

모든 에이전트의 기본 클래스입니다.

```python
class BaseAgent:
    """Base Agent class, provides run() interface."""

    model: Any
    name: str | None = None
    system_prompt: str | None = None
    max_steps: int | None = 5

    async def run(
        self,
        messages: list[ChatMessage] | InputChannel[ChatMessage],
        additional_kwargs: dict | None = None,
    ) -> AsyncGenerator[AgentResponse, None]:
        """Run agent, returns AgentResponse generator."""

    @abstractmethod
    async def _run(self, messages, additional_kwargs) -> AsyncGenerator[AgentResponse, None]:
        """Subclasses must implement this method."""

    async def run_tool_call(self, message: ChatMessage) -> list[ChatMessage]:
        """Extract tool calls from message and execute them."""
```

**주요 메서드**:
- `run()`: 에이전트 실행 진입점
- `run_tool_call()`: 메시지에서 도구 호출 추출 및 실행
- `has_tool_call()`: 메시지에 도구 호출 포함 여부 확인

### 2. BaseStepAgent (`cortex/agents/base_step_agent.py`)

스텝 기반 반복 실행을 구현하는 중간 클래스입니다.

```python
class BaseStepAgent(BaseAgent):
    """Base class for step-based Agent.
    Executes tasks by calling step() in a loop."""

    def __init__(self, context, config, provider, toolset):
        # 컨텍스트 제한 설정
        self._force_final_answer_enabled = True
        self._force_final_answer_upper_limit = 80000  # 토큰
        self._force_final_answer_lower_limit = 60000  # 토큰

    async def _run(self, messages, additional_kwargs) -> AsyncGenerator[AgentResponse, None]:
        """Main execution loop."""
        while self.current_round < self.max_steps:
            self._handle_context_overflow()  # 컨텍스트 오버플로우 처리
            async for response in self._step(self.context.get_all(), additional_kwargs):
                yield response

    @abstractmethod
    async def _step(self, messages, additional_kwargs) -> AsyncGenerator[AgentResponse, None]:
        """Execute a single step, subclasses must implement."""
```

**핵심 기능**:
- **토큰 추정**: `_estimate_token_length()` - tiktoken 기반 토큰 수 계산
- **컨텍스트 압축**: `_shrink_batch_search_results()` - 검색 결과 압축
- **오래된 메시지 제거**: `_drop_oldest_tool_cycle()` - 가장 오래된 도구 호출 제거
- **강제 종료 프롬프트**: `_insert_final_prompt()` - 컨텍스트 초과 시 최종 답변 유도

### 3. ReActAgent (`cortex/agents/react_agent.py`)

ReAct 패턴을 구현하는 핵심 에이전트입니다.

```python
class ReActAgent(BaseStepAgent):
    """ReActAgent - Specialized Agent for executing ReAct pattern."""

    async def _step(self, messages, additional_kwargs) -> AsyncGenerator[AgentResponse, None]:
        """Execute single step operation."""
        async for response_message in process_messages(
            self.system_prompt,
            messages,
            self.toolset(),
            self.model_api(),
            use_stream=True,
        ):
            yield response_message

            # 도구 호출 확인 및 실행
            if self.has_tool_call(message):
                tool_result_messages = await self.run_tool_call(message)
                for tool_result_msg in tool_result_messages:
                    yield AgentResponse(message=tool_result_msg, ...)
```

**ReAct 루프 핵심**:

```python
async def process_messages(system_prompt, messages, toolset, model_api, use_stream):
    """ReAct 메시지 처리 핵심 로직"""

    # 1. 시스템 프롬프트 추가
    infer_messages = messages.copy()
    infer_messages.insert(0, ChatMessage(role="system", content=system_prompt))

    # 2. 도구 스키마 준비
    tools_for_model = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": schema.description,
                "parameters": schema.parameters,
            },
        }
        for tool_name, schema in toolset.get_all_schemas().items()
    ]

    # 3. 모델 호출 (스트리밍)
    async for model_msg in model_api.chat_completion_stream(
        messages=infer_messages,
        tools=tools_for_model,
    ):
        yield AgentResponse(message=model_msg.message, ...)

    # 4. 완료 여부 확인 (도구 호출이 없으면 완료)
    is_finished = not BaseAgent.has_tool_call(response_message)
```

---

## ReAct 에이전트 패턴

### ReAct (Reasoning + Acting) 흐름

```
┌─────────────────────────────────────────────────────────────────┐
│                        ReAct Loop                               │
│                                                                 │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐      │
│  │ Thought │ → │ Action  │ → │Observa- │ → │ Thought │ → ... │
│  │(Reason) │    │(Tool)   │    │  tion   │    │(Reason) │      │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘      │
│       │              │              │              │            │
│       ▼              ▼              ▼              ▼            │
│  "검색이        batch_web_    검색 결과     "결과 분석       │
│   필요함"        surfer()      반환         완료, 추가        │
│                                             정보 필요"         │
└─────────────────────────────────────────────────────────────────┘
```

### 실행 상태 전이

```
┌──────────┐
│  START   │
└────┬─────┘
     │
     ▼
┌──────────┐     도구 호출 있음     ┌──────────┐
│ RUNNING  │ ◄───────────────────► │ RUNNING  │
│ (모델)   │                       │ (도구)   │
└────┬─────┘                       └────┬─────┘
     │                                  │
     │ 도구 호출 없음                     │
     ▼                                  │
┌──────────┐                            │
│ FINISHED │ ◄──────────────────────────┘
└──────────┘
```

### AgentResponse 타입

```python
class AgentResponse(BaseModel):
    agent_name: str | None = None
    message: ChatMessage | None = None
    message_type: str = AgentMessageType.FINAL.value  # STREAM | ACCUMULATED | FINAL
    status: str = AgentRunningStatus.RUNNING.value    # RUNNING | FINISHED | ERROR | STOPPED
    error_msg: str | None = None
    metadata: dict | None = None
```

---

## 도구 시스템

### 도구 구조 (`cortex/tools/`)

```
cortex/tools/
├── base.py              # Tool 추상 클래스
├── toolset.py           # ToolSet - 도구 관리 및 호출
├── function_tool.py     # FunctionTool - Python 함수 래퍼
├── mcp_tool.py          # MCPTool - Model Context Protocol
├── agent_tool.py        # AgentTool - 에이전트를 도구로 사용
├── client_tool.py       # ClientTool - 클라이언트 상호작용
└── session_tool.py      # SessionTool - 세션 관리
```

### ToolSet 클래스 (`cortex/tools/toolset.py`)

```python
class ToolSet:
    """Tool collection that manages tool registration, initialization, and invocation."""

    def __init__(self, channel=None, on_send=None):
        self._tools: Dict[str, Tool] = {}
        self._tool_factories: Dict[ToolType, Type[Tool]] = {
            ToolType.MCP: MCPTool,
            ToolType.FUNCTION: FunctionTool,
            ToolType.SESSION: SessionTool,
            ToolType.CLIENT: ClientTool,
            ToolType.AGENT: AgentTool,
        }

    def register(self, tool: Tool, name: str = None) -> None:
        """Register a tool."""

    async def call(self, tool_name: str, parameters: str, **kwargs) -> Any:
        """Call a tool."""

    def get_all_schemas(self) -> Dict[str, Any]:
        """Get schemas for all tools."""
```

### Deep Research 도구 4종 (`demo/tools/`)

#### 1. batch_web_surfer (`demo/tools/batch_web_surfer.py`)

**배치 웹 검색 및 URL 열기 도구**

```python
async def batch_web_surfer(
    action: Literal["batch_search", "batch_open"],
    queries: list[str] | None = None,  # batch_search 시 사용
    urls: list[str] | None = None,     # batch_open 시 사용
    topk: int = 50,                    # 반환할 결과 수
):
    """배치 Web 브라우저 도구

    배치 검색 기능:
    - 여러 쿼리 동시 실행
    - Reranker로 결과 자동 정렬

    배치 열기 기능:
    - 여러 URL 병렬 열기
    - 마크다운 변환
    """
    match action:
        case "batch_search":
            raw_result = await batch_search(querys=queries_list, topk=topk)
            return format_search_results(raw_result)
        case "batch_open":
            raw_result = await batch_open(urls=urls_list)
            return format_open_results(raw_result)
```

#### 2. file (`demo/tools/file.py`)

**파일 읽기/쓰기/목록 조회 도구**

```python
async def file(
    action: Literal["read", "write", "append", "list", "stat"],
    path: str,
    content: str | None = None,
):
    """파일 작업 도구

    - read: 파일 읽기
    - write: 파일 쓰기
    - append: 파일 추가
    - list: 디렉토리 목록
    - stat: 파일 정보
    """
```

#### 3. shell (`demo/tools/shell.py`)

**셸 명령 실행 도구**

```python
async def shell(command: str):
    """셸 명령 실행

    - 시스템 명령 실행
    - 스크립트 실행
    - 패키지 설치
    """
```

#### 4. todo (`demo/tools/todo.py`)

**태스크 및 계획 관리 도구**

```python
async def todo(
    updates: dict = None,  # Step ID → Todo 항목
):
    """태스크 관리 도구

    데이터 구조:
    {
        "step_id": {
            "task": "태스크 설명",
            "status": "pending|in_progress|completed|blocked",
            "priority": "low|medium|high|critical",
            "details": "추가 메모",
            "dependencies": ["의존 step ID"],
        }
    }

    작업 모드:
    - {} 빈 딕셔너리: 모든 태스크 읽기
    - 완전한 딕셔너리: 태스크 목록 완전 재작성
    - 부분 딕셔너리: 증분 업데이트
    - 값이 None: 해당 태스크 삭제
    """
```

### 도구 초기화 (`demo/dr_agent/dr_agent.py`)

```python
async def init_dr_tools(context_id: str | None = None) -> ToolSet:
    """Initialize deep research toolset."""
    toolset = ToolSet()

    # 1. Shell tool
    shell_tool = create_shell_tool()
    toolset.register(shell_tool)

    # 2. Web Surfer tool
    web_surfer_tool = create_batch_web_surfer_tool()
    toolset.register(web_surfer_tool)

    # 3. File tool
    file_tool = create_file_tool()
    toolset.register(file_tool)

    # 4. Todo tool
    todo_tool = create_todo_tool(context_id=context_id)
    toolset.register(todo_tool)

    return toolset
```

---

## 컨텍스트 관리

### 컨텍스트 오버플로우 처리

Deep Research는 긴 리서치 세션에서 컨텍스트 길이가 급격히 증가할 수 있습니다. 이를 관리하기 위한 메커니즘:

```python
# 기본 설정 (config.yaml)
context_upper_limit: 80000  # 토큰 상한선
context_lower_limit: 60000  # 토큰 하한선
```

### 2단계 히스테리시스 메커니즘

```
토큰 수
   ▲
80K│─────────────────── upper_limit (강제 종료 시작)
   │         ┌─────────────────────────
   │         │ 압축 및 제거 영역
60K│─────────┴────────── lower_limit (목표 수준)
   │
   └──────────────────────────────────────► 시간
```

### 컨텍스트 압축 전략

```python
def _handle_context_overflow(self) -> None:
    """컨텍스트 오버플로우 처리"""

    token_estimate = _estimate_token_length(self.context.get_all(), self._model_name)

    if token_estimate < self._force_final_answer_upper_limit:
        return  # 정상 범위

    # 1단계: 검색 결과 압축
    while token_estimate >= self._force_final_answer_lower_limit:
        if self._shrink_batch_search_results():
            continue

        # 2단계: 오래된 검색 도구 호출 제거
        if self._drop_oldest_tool_cycle(self._is_search_tool_call, "search"):
            continue

        break

    # 3단계: 여전히 초과하면 강제 최종 답변 프롬프트 삽입
    if final_tokens >= self._force_final_answer_lower_limit:
        self._ensure_context_within_upper_limit()
        self._insert_final_prompt()
```

### 검색 결과 압축

```python
def _compress_batch_search_result(content: str) -> str:
    """검색 결과에서 상세 콘텐츠 제거"""
    # <content>...</content> 태그 내용 제거
    compressed = re.sub(r"<content>.*?</content>\s*", "", content, flags=re.S)
    # 압축됨을 표시
    compressed = compressed.replace(
        "<batch_search_results>",
        "<batch_search_results_compressed>"
    )
    return compressed
```

---

## 실행 흐름

### 전체 실행 시퀀스

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          실행 시퀀스 다이어그램                           │
└─────────────────────────────────────────────────────────────────────────┘

사용자                 dr_agent              ReActAgent            ToolSet
  │                       │                      │                    │
  │  리서치 요청           │                      │                    │
  ├──────────────────────►│                      │                    │
  │                       │                      │                    │
  │                       │  make_dr_agent()     │                    │
  │                       ├─────────────────────►│                    │
  │                       │                      │                    │
  │                       │  init_dr_tools()     │                    │
  │                       ├──────────────────────┼───────────────────►│
  │                       │                      │   4개 도구 등록     │
  │                       │                      │◄───────────────────┤
  │                       │                      │                    │
  │                       │     agent.run()      │                    │
  │                       ├─────────────────────►│                    │
  │                       │                      │                    │
  │                       │                      │ ┌────────────────┐ │
  │                       │                      │ │   ReAct Loop   │ │
  │                       │                      │ │                │ │
  │                       │                      │ │ 1. 모델 호출    │ │
  │                       │                      │ │ 2. 도구 호출    ├─┤
  │                       │                      │ │ 3. 결과 통합    │ │
  │                       │                      │ │ 4. 반복/종료   │ │
  │                       │                      │ └────────────────┘ │
  │                       │                      │                    │
  │                       │ AgentResponse (스트림)│                    │
  │◄──────────────────────┼──────────────────────┤                    │
  │                       │                      │                    │
  │  최종 보고서           │                      │                    │
  │◄──────────────────────┤                      │                    │
```

### Deep Research Agent 생성 (`demo/dr_agent/dr_agent.py`)

```python
async def make_dr_agent(
    config: AgentConfig,
    context_id: str | None = None,
    provider_type: str | None = None,
) -> BaseAgent:
    """Create Deep Research Agent."""

    if context_id is None:
        context_id = uuid4().hex

    # 1. 도구 초기화
    toolset = await init_dr_tools(context_id=context_id)

    # 2. 컨텍스트 생성
    context = make_simple_context(context_id)

    # 3. 모델 프로바이더 생성
    provider = StepFunModelProvider(model_params=config.model)

    # 4. ReActAgent 생성 및 반환
    return ReActAgent(
        context=context,
        config=config,
        toolset=toolset,
        provider=provider
    )


def get_dr_agent_config() -> AgentConfig:
    """기본 설정 반환"""
    return AgentConfig(
        name="DeepResearchAgent",
        system_prompt=DEEP_RESEARCH_SYSTEM_PROMPT,  # 5단계 워크플로우
        model=ModelParams(
            name="step-dr-1",
            infer_kwargs={
                "max_tokens": 16384,
                "temperature": 0.8,
                "stream": True,
                "reasoning_format": "deepseek-style",
            },
        ),
        max_steps=50,
        extra_config={
            "force_final_answer": True,
        },
    )
```

---

## 코드 구조

### 디렉토리 구조

```
StepDeepResearch/
├── cortex/                     # 핵심 프레임워크
│   ├── agents/                 # 에이전트 구현
│   │   ├── base_agent.py       # BaseAgent 추상 클래스
│   │   ├── base_step_agent.py  # BaseStepAgent (스텝 기반)
│   │   ├── react_agent.py      # ReActAgent (핵심)
│   │   ├── types.py            # AgentConfig, AgentResponse 등
│   │   ├── checkpoint_agent/   # 상태 저장/복원
│   │   └── input/              # 입력 채널
│   │
│   ├── context/                # 컨텍스트 관리
│   │   ├── base_context.py     # 추상 베이스
│   │   ├── simple_context.py   # 메모리 기반
│   │   └── file_context.py     # 파일 기반
│   │
│   ├── model/                  # 모델 프로바이더
│   │   ├── definition.py       # ChatMessage, ContentBlockType 등
│   │   ├── provider.py         # ModelProvider 추상 클래스
│   │   ├── stepfun_provider.py # StepFun API 구현
│   │   └── stepfun_chat.py     # API 클라이언트
│   │
│   ├── tools/                  # 도구 시스템
│   │   ├── base.py             # Tool 추상 클래스
│   │   ├── toolset.py          # ToolSet 관리
│   │   ├── function_tool.py    # Python 함수 래퍼
│   │   └── mcp_tool.py         # MCP 프로토콜
│   │
│   ├── orchestrator/           # 다중 에이전트 조율
│   ├── server/                 # HTTP/WebSocket 서버
│   └── runtime_config.py       # 런타임 설정
│
├── demo/                       # Deep Research 구현
│   ├── dr_agent/
│   │   └── dr_agent.py         # DR 에이전트 팩토리
│   ├── tools/
│   │   ├── batch_web_surfer.py # 배치 웹 도구
│   │   ├── batch_search.py     # 검색 구현
│   │   ├── batch_open.py       # URL 열기 구현
│   │   ├── file.py             # 파일 도구
│   │   ├── shell.py            # 셸 도구
│   │   └── todo.py             # 태스크 관리 도구
│   └── server.py               # 데모 서버
│
├── agentkit/                   # 트레이싱/모니터링
│   └── trace/
│
├── scripts/                    # 유틸리티 스크립트
│   └── runner.py               # 태스크 러너
│
├── config.yaml                 # 런타임 설정
└── pyproject.toml              # 프로젝트 설정
```

### 핵심 파일 매핑

| 기능 | 파일 | 핵심 클래스/함수 |
|------|------|-----------------|
| DR 에이전트 생성 | `demo/dr_agent/dr_agent.py` | `make_dr_agent()`, `init_dr_tools()` |
| ReAct 로직 | `cortex/agents/react_agent.py` | `ReActAgent`, `process_messages()` |
| 스텝 실행 | `cortex/agents/base_step_agent.py` | `BaseStepAgent`, `_handle_context_overflow()` |
| 도구 관리 | `cortex/tools/toolset.py` | `ToolSet` |
| 배치 검색 | `demo/tools/batch_search.py` | `batch_search()` |
| 태스크 관리 | `demo/tools/todo.py` | `todo()`, `TodoCollection` |
| 모델 API | `cortex/model/stepfun_provider.py` | `StepFunModelProvider` |

---

## LangGraph와의 비교

AI Agent 개발에 LangGraph를 주로 사용하는 개발자를 위해, 이 프로젝트와의 차이점을 비교합니다.

### 아키텍처 비교

| 측면 | Step-DeepResearch | LangGraph |
|------|-------------------|-----------|
| **그래프 구조** | 암묵적 ReAct 루프 | 명시적 그래프 정의 |
| **상태 관리** | `BaseContext` 클래스 | `State` TypedDict |
| **에지/전이** | `_check_if_finished()` 조건부 | 명시적 `add_edge`, `add_conditional_edge` |
| **도구 호출** | `ToolSet.call()` | `ToolNode` 또는 `bind_tools()` |
| **체크포인트** | `CheckpointAgent` | `MemorySaver`, `SqliteSaver` |

### LangGraph 스타일 의사 코드

Step-DeepResearch의 ReAct 루프를 LangGraph 스타일로 표현하면:

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    current_step: int

def should_continue(state: AgentState) -> str:
    """도구 호출이 있으면 계속, 없으면 종료"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

def agent_node(state: AgentState) -> AgentState:
    """모델 호출 (ReAct의 Reasoning)"""
    response = model.invoke(state["messages"])
    return {"messages": [response], "current_step": state["current_step"] + 1}

def tool_node(state: AgentState) -> AgentState:
    """도구 실행 (ReAct의 Acting)"""
    results = toolset.call(state["messages"][-1].tool_calls)
    return {"messages": results}

# 그래프 구성
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

# 컴파일
app = graph.compile(checkpointer=MemorySaver())
```

### Step-DeepResearch 방식의 장점

1. **단순성**: 명시적 그래프 정의 없이 `while` 루프로 구현
2. **내장 컨텍스트 관리**: 토큰 추정, 압축, 오버플로우 처리 내장
3. **도메인 특화**: Deep Research에 최적화된 도구와 프롬프트
4. **스트리밍 네이티브**: `AsyncGenerator` 기반 스트리밍 출력

### LangGraph로 마이그레이션 시 고려사항

```python
# Step-DeepResearch 컴포넌트를 LangGraph에서 재사용

from demo.tools.batch_web_surfer import batch_web_surfer
from demo.tools.todo import todo
from langgraph.prebuilt import ToolNode

# 도구 래핑
tools = [batch_web_surfer, todo, file, shell]
tool_node = ToolNode(tools)

# 컨텍스트 관리 로직 재사용
from cortex.agents.base_step_agent import _estimate_token_length, _compress_batch_search_result
```

---

## 시스템 프롬프트 (5단계 워크플로우)

Deep Research Agent의 시스템 프롬프트는 5단계 워크플로우를 정의합니다:

### 1. 초기 조사 (Initiate Investigation)

```
문제 분석 → 핵심 정보 식별 → todo 도구로 계획 수립 → 검색 시작
```

### 2. 반복적 정보 수집 및 반성 (Iterative Gathering & Reflection)

```
- 검색 실패 시: 키워드 조정, topK 증가
- 정보 충분성 평가: 모든 측면 커버 여부 확인
- 정보 깊이 추구: 권위 있는 출처 추가 탐색
- 신뢰도 평가: 출처의 신뢰성 검토
```

### 3. 다중 소스 교차 검증 (Multi-Source Cross-Validation)

```
- 단일 소스 의존 금지
- 다른 검색 엔진/데이터베이스로 검증
- 코드 실행으로 수치/로직 검증
```

### 4. 제약조건 체크리스트 (Constraint Checklist)

```
원본 질문의 모든 제약조건 충족 여부 확인
예: 시간 범위, 지역, 특정 기술 등
```

### 5. 계산 및 연산 검증 (Calculation Verification)

```
추론 과정의 모든 계산을 코드로 검증
예: print(a+b) 로 합계 확인
```

---

## 환경 변수

| 변수명 | 용도 | 기본값 |
|--------|------|--------|
| `STEP_API_KEY` | StepFun API 키 | (필수) |
| `STEP_MODEL_API_KEY` | 모델 전용 API 키 | `STEP_API_KEY` 폴백 |
| `MODEL_BASE` | API 베이스 URL | `https://api.stepfun.com` |
| `MODEL_PROVIDER` | 모델 프로바이더 | `stepfun` |
| `STEP_SEARCH_AUTH_TOKEN` | 웹 검색 토큰 | (필수) |

---

## 참고 자료

- [논문: Step-DeepResearch Technical Report (arXiv:2512.20491)](https://arxiv.org/abs/2512.20491)
- [GitHub Repository](https://github.com/stepfun-ai/StepDeepResearch)
- [Hugging Face Papers](https://huggingface.co/papers/2512.20491)
- [StepFun Open Platform](https://platform.stepfun.com/)
