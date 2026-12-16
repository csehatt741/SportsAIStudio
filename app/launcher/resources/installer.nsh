!macro customUnInstall
  ${ifNot} ${isUpdated}
    ${if} $installMode == "all"
      SetShellVarContext current
    ${endif}

    IfFileExists "$LOCALAPPDATA\SportsAIStudio\*.*" 0 skip_sportsai_app_data
      ${if} ${Silent}
        ClearErrors
        ${GetParameters} $R0
        ${GetOptions} $R0 "--delete-app-data" $R1
        ${ifNot} ${Errors}
          DetailPrint "Removing SportsAI Studio app data and cached packages..."
          RMDir /r "$LOCALAPPDATA\SportsAIStudio"
        ${endif}
      ${else}
        MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Remove SportsAI Studio app data, models, detections, configuration, and cached uv packages?$\r$\n$\r$\nLocation: $LOCALAPPDATA\SportsAIStudio$\r$\n$\r$\nChoose No to keep your data for a future reinstall." IDNO skip_sportsai_app_data
        DetailPrint "Removing SportsAI Studio app data and cached packages..."
        RMDir /r "$LOCALAPPDATA\SportsAIStudio"
      ${endif}
    skip_sportsai_app_data:

    ${if} $installMode == "all"
      SetShellVarContext all
    ${endif}
  ${endif}
!macroend
