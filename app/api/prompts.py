import uuid
import yaml
from fastapi import APIRouter, HTTPException, File, Request, UploadFile, Depends
from fastapi.responses import JSONResponse
from app.dependencies import get_prompt_service, require_auth
from app.services.qa.prompt_service import PromptService
from app.core.logging import get_logger
from langfuse import propagate_attributes

logger = get_logger(__name__)
router = APIRouter(
    prefix="/prompts", tags=["prompts"], dependencies=[Depends(require_auth)]
)


@router.post("/cache/flush")
async def clear_cache(service: PromptService = Depends(get_prompt_service)):
    """clear local prompt cache"""
    service.clear_cache()
    logger.info("cache has been cleared")
    return JSONResponse(content={"message": "All prompts are removed from cache."})


@router.post("/prompt")
async def create_prompt(
    request: Request,
    prompt_file: UploadFile = File(...),
    service: PromptService = Depends(get_prompt_service),
):
    """create prompt from user file"""
    langfuse = service.client
    logger.info("!!!received redirected request!!!")
    trace_id = langfuse.create_trace_id()
    user_id = request.headers.get("X-User-Id", "testuser")
    session_id = request.headers.get("X-Session-Id", str(uuid.uuid4()))

    with langfuse.start_as_current_observation(
        trace_context={"trace_id": trace_id},
        name="docq-prompt",
        level="DEFAULT",
        metadata={
            "client_ip": request.client.host if request.client else "unknown",
            "user_id": user_id,
            "tags": ["docq"],
        },
    ) as span:
        with propagate_attributes(
            user_id=user_id,
            session_id=session_id,
        ):
            try:
                # Get the current observation ID
                observation_id = langfuse.get_current_observation_id()
                logger.info(
                    f"!!!received redirected request with observation-id[{observation_id}]!!!"
                )
                if not prompt_file.filename.endswith((".yaml", ".yaml")):
                    raise HTTPException(
                        status_code=400,
                        detail="invalid file, only yaml files are accepted.",
                    )

                try:
                    file_content = await prompt_file.read()
                    data = yaml.safe_load(file_content)
                except yaml.YAMLError as e:
                    raise HTTPException(
                        status_code=400, detail=f"invalid yaml error: {e}"
                    )
                except Exception as e:
                    raise HTTPException(
                        status_code=400, detail=f"error while processing file error:{e}"
                    )

                if "name" not in data and "prompt" not in data:
                    raise HTTPException(
                        status_code=422,
                        detail="file must contain name and prompt fields",
                    )

                name = data["name"]
                prompt = data["prompt"]
                labels = data.get("labels", [])
                config = data.get("config", {})

                await service.create_prompt(
                    prompt=prompt,
                    prompt_name=name,
                    prompt_labels=labels,
                    prompt_metadata=config,
                )

                return JSONResponse(
                    content={"message": f"Prompt '{name}' created successfully."},
                    status_code=201,
                )

            except Exception as e:
                logger.exception("prompt creation failed")
                span.update(
                    output={"error": str(e)}, level="ERROR", status_message="error"
                )
                langfuse.flush()
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error while creating prompt.",
                )
